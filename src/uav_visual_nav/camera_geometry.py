from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsic parameters."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError("fx and fy must be positive")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @property
    def K_inv(self) -> np.ndarray:
        # Closed form avoids recomputing np.linalg.inv for every pixel.
        return np.array(
            [
                [1.0 / self.fx, 0.0, -self.cx / self.fx],
                [0.0, 1.0 / self.fy, -self.cy / self.fy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class GimbalPose:
    """
    Camera/gimbal orientation and position in local ENU (East-North-Up).
    Angles are in degrees:
      - roll_deg: right-handed rotation around North
      - pitch_deg: tilt from nadir (0 = straight down, >0 = toward North before yaw)
      - yaw_deg: clockwise heading from North (0 = North, 90 = East)
    """

    east_m: float
    north_m: float
    alt_agl_m: float
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(v)
            for v in (
                self.east_m,
                self.north_m,
                self.alt_agl_m,
                self.roll_deg,
                self.pitch_deg,
                self.yaw_deg,
            )
        ):
            raise ValueError("Gimbal pose values must be finite")


class UAVCameraProjector:
    """
    Projective geometry for a UAV onboard camera:
      1. Pixel (u, v) -> local ENU ground point via ray-plane intersection.
      2. Local ENU ground point -> pixel via the inverse projection.
      3. Oblique image -> North-up virtual nadir patch at a target GSD.
    """

    def __init__(self, intrinsics: CameraIntrinsics) -> None:
        self.intrinsics = intrinsics
        self._k_inv = intrinsics.K_inv

    @staticmethod
    def rotation_cam_to_enu(pose: GimbalPose) -> np.ndarray:
        """
        Return R_enu_cam mapping camera coordinates to local ENU.

        Camera convention: X right, Y down, Z optical axis.
        At zero angles camera X is East, camera Y is South, camera Z is Down.
        """
        roll = np.deg2rad(pose.roll_deg)
        pitch = np.deg2rad(pose.pitch_deg)
        yaw = np.deg2rad(pose.yaw_deg)

        r_base = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float64,
        )
        rx = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, np.cos(pitch), -np.sin(pitch)],
                [0.0, np.sin(pitch), np.cos(pitch)],
            ],
            dtype=np.float64,
        )
        ry = np.array(
            [
                [np.cos(roll), 0.0, np.sin(roll)],
                [0.0, 1.0, 0.0],
                [-np.sin(roll), 0.0, np.cos(roll)],
            ],
            dtype=np.float64,
        )
        rz_cw = np.array(
            [
                [np.cos(yaw), np.sin(yaw), 0.0],
                [-np.sin(yaw), np.cos(yaw), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return rz_cw @ ry @ rx @ r_base

    def try_pixel_to_enu(
        self,
        u: float,
        v: float,
        pose: GimbalPose,
    ) -> tuple[float, float] | None:
        """Project a pixel to the ground plane, returning None above the horizon."""
        if pose.alt_agl_m <= 0.0:
            raise ValueError(f"Altitude AGL must be positive, got {pose.alt_agl_m}")

        ray_cam = self._k_inv @ np.array([u, v, 1.0], dtype=np.float64)
        ray_enu = self.rotation_cam_to_enu(pose) @ ray_cam
        if ray_enu[2] >= -1e-9:
            return None

        t = -pose.alt_agl_m / ray_enu[2]
        return (
            float(pose.east_m + t * ray_enu[0]),
            float(pose.north_m + t * ray_enu[1]),
        )

    def pixel_to_enu(self, u: float, v: float, pose: GimbalPose) -> tuple[float, float]:
        """Intersect the camera ray through pixel (u, v) with ground Z = 0."""
        result = self.try_pixel_to_enu(u, v, pose)
        if result is None:
            raise ValueError(
                "Camera ray points above or parallel to the horizon; no ground intersection."
            )
        return result

    def enu_to_pixel(self, east_m: float, north_m: float, pose: GimbalPose) -> tuple[float, float]:
        """Project a ground point at Z = 0 into image pixels."""
        if pose.alt_agl_m <= 0.0:
            raise ValueError(f"Altitude AGL must be positive, got {pose.alt_agl_m}")

        p_enu = np.array([east_m, north_m, 0.0], dtype=np.float64)
        camera_origin_enu = np.array(
            [pose.east_m, pose.north_m, pose.alt_agl_m], dtype=np.float64
        )
        p_cam = self.rotation_cam_to_enu(pose).T @ (p_enu - camera_origin_enu)
        if p_cam[2] <= 1e-9:
            raise ValueError("Ground point is behind the camera")

        uv = self.intrinsics.K @ p_cam
        return float(uv[0] / uv[2]), float(uv[1] / uv[2])

    def bbox_footpoint_to_enu(
        self,
        bbox_xyxy: tuple[float, float, float, float],
        pose: GimbalPose,
    ) -> tuple[float, float]:
        """Project the bottom-centre of a detection bbox to ENU."""
        x1, _, x2, y2 = bbox_xyxy
        u_foot = float(
            np.clip(0.5 * (x1 + x2), 0.0, self.intrinsics.width - 1.0)
        )
        v_foot = float(np.clip(y2, 0.0, self.intrinsics.height - 1.0))
        return self.pixel_to_enu(u_foot, v_foot, pose)

    def get_ground_footprint_enu(self, pose: GimbalPose) -> np.ndarray:
        """Return image corner projections on the ground as [TL, TR, BR, BL]."""
        w, h = self.intrinsics.width, self.intrinsics.height
        corners_px = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
        points: list[tuple[float, float]] = []
        for index, (u, v) in enumerate(corners_px):
            point = self.try_pixel_to_enu(u, v, pose)
            if point is None:
                raise ValueError(
                    f"Image corner {index} at ({u}, {v}) does not intersect the ground; "
                    "the footprint crosses the horizon."
                )
            points.append(point)
        return np.asarray(points, dtype=np.float64)

    def compute_nadir_homography(
        self,
        pose: GimbalPose,
        target_gsd_m_per_px: float,
        out_size: tuple[int, int] = (512, 512),
    ) -> np.ndarray:
        """Map raw pixels to a North-up nadir patch centred under the UAV."""
        if target_gsd_m_per_px <= 0.0:
            raise ValueError("target_gsd_m_per_px must be positive")
        out_w, out_h = out_size
        if out_w <= 0 or out_h <= 0:
            raise ValueError("out_size must be positive")

        cx_out, cy_out = out_w / 2.0, out_h / 2.0
        w, h = self.intrinsics.width, self.intrinsics.height
        src_pts = np.array(
            [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float32
        )
        ground_enu = self.get_ground_footprint_enu(pose)

        # North-up image: +X East, +Y South (image Y grows down).
        dst_x = cx_out + (ground_enu[:, 0] - pose.east_m) / target_gsd_m_per_px
        dst_y = cy_out - (ground_enu[:, 1] - pose.north_m) / target_gsd_m_per_px
        dst_pts = np.stack([dst_x, dst_y], axis=1).astype(np.float32)

        homography = cv2.getPerspectiveTransform(src_pts, dst_pts)
        if (
            homography is None
            or not np.all(np.isfinite(homography))
            or abs(float(np.linalg.det(homography))) < 1e-12
        ):
            raise RuntimeError("Degenerate nadir rectification homography")
        return homography

    def warp_to_virtual_nadir(
        self,
        image: np.ndarray,
        pose: GimbalPose,
        target_gsd_m_per_px: float,
        out_size: tuple[int, int] = (512, 512),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rectify an oblique frame to a North-aligned nadir patch."""
        if image is None or image.size == 0:
            raise ValueError("image must be non-empty")
        homography = self.compute_nadir_homography(pose, target_gsd_m_per_px, out_size)
        warped = cv2.warpPerspective(
            image,
            homography,
            out_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        return warped, homography
