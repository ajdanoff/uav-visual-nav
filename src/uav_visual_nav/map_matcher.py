from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class GeoOrthoMap:
    """
    Georeferenced nadir orthomosaic in local metric ENU coordinates.

    Top-left pixel (0, 0) corresponds to (origin_east_m, origin_north_m).
    +X moves East (+gsd_m_per_px), +Y moves South (-gsd_m_per_px).
    """

    image: np.ndarray
    gsd_m_per_px: float
    origin_east_m: float
    origin_north_m: float

    def __post_init__(self) -> None:
        if self.image is None or self.image.size == 0:
            raise ValueError("Orthomosaic image must be non-empty")
        if self.image.ndim not in (2, 3):
            raise ValueError("Orthomosaic image must be grayscale or BGR")
        if self.gsd_m_per_px <= 0.0:
            raise ValueError("gsd_m_per_px must be positive")
        if not np.isfinite(self.origin_east_m) or not np.isfinite(self.origin_north_m):
            raise ValueError("Orthomosaic origin must contain finite values")

    @property
    def height_px(self) -> int:
        return int(self.image.shape[0])

    @property
    def width_px(self) -> int:
        return int(self.image.shape[1])

    def enu_to_pixel(self, east_m: float, north_m: float) -> tuple[float, float]:
        px = (east_m - self.origin_east_m) / self.gsd_m_per_px
        py = (self.origin_north_m - north_m) / self.gsd_m_per_px
        return float(px), float(py)

    def pixel_to_enu(self, px: float, py: float) -> tuple[float, float]:
        east = self.origin_east_m + px * self.gsd_m_per_px
        north = self.origin_north_m - py * self.gsd_m_per_px
        return float(east), float(north)

    def extract_search_tile(
        self,
        center_east_m: float,
        center_north_m: float,
        search_radius_m: float,
    ) -> tuple[np.ndarray, tuple[int, int]]:
        """
        Crop a square search ROI around the predicted EKF position.

        Returns:
            tile_image: cropped image.
            (offset_px_x, offset_px_y): tile origin in full-map pixels.
        """
        if search_radius_m <= 0.0:
            raise ValueError("search_radius_m must be positive")

        cx, cy = self.enu_to_pixel(center_east_m, center_north_m)
        radius_px = int(np.ceil(search_radius_m / self.gsd_m_per_px))

        x1 = max(0, round(cx) - radius_px)
        y1 = max(0, round(cy) - radius_px)
        x2 = min(self.width_px, round(cx) + radius_px)
        y2 = min(self.height_px, round(cy) + radius_px)

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Predicted UAV position lies outside orthomosaic bounds")

        return self.image[y1:y2, x1:x2], (x1, y1)


@dataclass(frozen=True)
class MapMatchResult:
    matched: bool
    east_m: float
    north_m: float
    inliers: int
    total_matches: int
    inlier_ratio: float
    # Image-frame rotation of the nadir patch relative to the orthomosaic.
    # Positive is clockwise in pixel coordinates (X East, Y South).
    # This is NOT a compass heading and must not be fed to EKF as yaw directly.
    estimated_yaw_deg: float
    covariance_enu: np.ndarray  # 2x2 position covariance, m^2

    @property
    def rotation_deg(self) -> float:
        """Alias with explicit image-frame semantics."""
        return self.estimated_yaw_deg


class OrthoMapMatcher:
    """
    Visual map-matching engine for North-aligned virtual nadir UAV frames.

    Backends:
      - "akaze": OpenCV AKAZE, binary descriptors, no external weights.
      - "orb": OpenCV ORB, binary descriptors, no external weights.
      - "onnx": external keypoint/descriptor model via ONNX Runtime.

    ONNX contract:
      - input: float32 tensor [1, C, H, W], normalized to [0, 1];
      - outputs: keypoints [1, N, 2] in input-image pixels and
        descriptors [1, N, D] in the same order.
      The model is expected to perform its own score filtering and NMS.
    """

    def __init__(
        self,
        ortho_map: GeoOrthoMap,
        backend: str = "akaze",
        onnx_model_path: str | Path | None = None,
        min_inliers: int = 12,
        ransac_reproj_thresh_px: float = 4.0,
        ratio_threshold: float = 0.78,
        min_inlier_span_px: float = 20.0,
        scale_tolerance: float = 0.10,
    ) -> None:
        if min_inliers < 3:
            raise ValueError("min_inliers must be at least 3")
        if ransac_reproj_thresh_px <= 0.0:
            raise ValueError("ransac_reproj_thresh_px must be positive")
        if not 0.0 < ratio_threshold < 1.0:
            raise ValueError("ratio_threshold must be in (0, 1)")
        if min_inlier_span_px < 0.0:
            raise ValueError("min_inlier_span_px must be non-negative")
        if not 0.0 <= scale_tolerance < 0.5:
            raise ValueError("scale_tolerance must be in [0, 0.5)")

        self.ortho_map = ortho_map
        self.backend = backend.lower()
        self.min_inliers = int(min_inliers)
        self.ransac_reproj_thresh_px = float(ransac_reproj_thresh_px)
        self.ratio_threshold = float(ratio_threshold)
        self.min_inlier_span_px = float(min_inlier_span_px)
        self.scale_tolerance = float(scale_tolerance)
        self._ort_session = None
        self._detector = None
        self._norm_type: int | None = None

        if self.backend == "onnx":
            if onnx_model_path is None:
                raise ValueError("onnx_model_path must be provided when backend='onnx'")
            import onnxruntime as ort

            self._ort_session = ort.InferenceSession(
                str(onnx_model_path),
                providers=["CPUExecutionProvider"],
            )
        elif self.backend in {"akaze", "orb"}:
            self._detector = None
            self._norm_type = cv2.NORM_HAMMING

            if self.backend == "akaze":
                if hasattr(cv2, "AKAZE_create"):
                    self._detector = cv2.AKAZE_create(threshold=0.0005)
                elif hasattr(cv2, "AKAZE"):
                    self._detector = cv2.AKAZE.create(threshold=0.0005)

            if self._detector is None:
                if hasattr(cv2, "ORB_create"):
                    self._detector = cv2.ORB_create(nfeatures=1500, fastThreshold=10)
                elif hasattr(cv2, "ORB"):
                    self._detector = cv2.ORB.create(nfeatures=1500, fastThreshold=10)

            if self._detector is None:
                # Pure OpenCV/NumPy Shi-Tomasi + normalized patch descriptor fallback
                self._norm_type = cv2.NORM_L2
        else:
            raise ValueError(f"Unsupported matcher backend: {backend}")


    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            if image.shape[2] == 4:
                return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    @staticmethod
    def _extract_shi_tomasi_descriptors(
        gray: np.ndarray, valid_mask: np.ndarray, max_corners: int = 800, patch_radius: int = 8
    ) -> tuple[np.ndarray, np.ndarray | None]:
        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=max_corners,
            qualityLevel=0.01,
            minDistance=8,
            mask=valid_mask,
        )
        if corners is None or len(corners) == 0:
            return np.empty((0, 2), dtype=np.float32), None

        h, w = gray.shape
        r = patch_radius
        pts_list: list[list[float]] = []
        desc_list: list[np.ndarray] = []

        for pt in corners.reshape(-1, 2):
            x, y = int(round(float(pt[0]))), int(round(float(pt[1])))
            if x < r or x >= w - r or y < r or y >= h - r:
                continue
            patch = gray[y - r : y + r + 1, x - r : x + r + 1].astype(np.float32)
            patch -= patch.mean()
            norm = float(np.linalg.norm(patch))
            if norm < 1e-4:
                continue
            pts_list.append([float(pt[0]), float(pt[1])])
            desc_list.append((patch / norm).ravel())

        if not pts_list:
            return np.empty((0, 2), dtype=np.float32), None
        return np.array(pts_list, dtype=np.float32), np.vstack(desc_list).astype(np.float32)


    def _extract_features(
        self,
        image: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        gray = self._to_gray(image)
        if gray.size == 0:
            return np.empty((0, 2), dtype=np.float32), None

        # Black pixels are treated as invalid warp/map borders.
        valid_mask = (gray > 0).astype(np.uint8) * 255

        if self._ort_session is not None:
            inp = gray.astype(np.float32)[None, None, :, :] / 255.0
            input_name = self._ort_session.get_inputs()[0].name
            outputs = self._ort_session.run(None, {input_name: inp})
            if len(outputs) < 2:
                raise RuntimeError("ONNX model must return keypoints and descriptors")

            keypoints = np.asarray(outputs[0], dtype=np.float32)
            descriptors = np.asarray(outputs[1], dtype=np.float32)
            if keypoints.ndim == 3:
                keypoints = keypoints[0]
            if descriptors.ndim == 3:
                descriptors = descriptors[0]
            if keypoints.ndim != 2 or keypoints.shape[1] < 2:
                raise RuntimeError("ONNX keypoints must have shape [N, 2]")
            if descriptors.ndim != 2 or len(descriptors) != len(keypoints):
                raise RuntimeError("ONNX descriptors must have shape [N, D]")

            valid = np.all(np.isfinite(keypoints[:, :2]), axis=1) & np.all(
                np.isfinite(descriptors), axis=1
            )
            return keypoints[valid, :2], descriptors[valid]

        if self._detector is None:
            return self._extract_shi_tomasi_descriptors(gray, valid_mask)

        kps, desc = self._detector.detectAndCompute(gray, valid_mask)
        if not kps or desc is None:
            return np.empty((0, 2), dtype=np.float32), None

        pts = np.asarray([kp.pt for kp in kps], dtype=np.float32)
        return pts, desc

    def _estimate_similarity(
        self,
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        try:
            M, inlier_mask = cv2.estimateAffinePartial2D(
                src_pts,
                dst_pts,
                method=getattr(cv2, "USAC_MAGSAC", cv2.RANSAC),
                ransacReprojThreshold=self.ransac_reproj_thresh_px,
                maxIters=2000,
                confidence=0.995,
            )
        except cv2.error:
            M, inlier_mask = cv2.estimateAffinePartial2D(
                src_pts,
                dst_pts,
                method=cv2.RANSAC,
                ransacReprojThreshold=self.ransac_reproj_thresh_px,
                maxIters=2000,
                confidence=0.995,
            )
        return M, inlier_mask


    def _failed_result(
        self,
        prior_east_m: float,
        prior_north_m: float,
        total_matches: int = 0,
        inliers: int = 0,
        inlier_ratio: float = 0.0,
    ) -> MapMatchResult:
        return MapMatchResult(
            matched=False,
            east_m=prior_east_m,
            north_m=prior_north_m,
            inliers=inliers,
            total_matches=total_matches,
            inlier_ratio=inlier_ratio,
            estimated_yaw_deg=0.0,
            covariance_enu=np.eye(2, dtype=np.float64) * 1e6,
        )

    def match_nadir_patch(
        self,
        nadir_patch: np.ndarray,
        prior_east_m: float,
        prior_north_m: float,
        search_radius_m: float = 150.0,
    ) -> MapMatchResult:
        """
        Register a North-up nadir patch against the local orthomosaic tile.

        The patch centre is assumed to be the UAV ground position.
        """
        if nadir_patch is None or nadir_patch.size == 0:
            raise ValueError("nadir_patch must be non-empty")

        tile, (off_x, off_y) = self.ortho_map.extract_search_tile(
            prior_east_m, prior_north_m, search_radius_m
        )

        pts_uav, desc_uav = self._extract_features(nadir_patch)
        pts_map, desc_map = self._extract_features(tile)

        if (
            desc_uav is None
            or desc_map is None
            or len(pts_uav) < self.min_inliers
            or len(pts_map) < self.min_inliers
        ):
            return self._failed_result(prior_east_m, prior_north_m)

        norm = cv2.NORM_L2 if self._ort_session is not None else self._norm_type
        if norm is None:
            raise RuntimeError("Descriptor norm type is not initialized")

        matcher = cv2.BFMatcher(norm, crossCheck=False)
        knn_matches = matcher.knnMatch(desc_uav, desc_map, k=2)

        good: list[cv2.DMatch] = []
        for pair in knn_matches:
            if len(pair) == 2 and pair[0].distance < self.ratio_threshold * pair[1].distance:
                good.append(pair[0])

        if len(good) < self.min_inliers:
            return self._failed_result(
                prior_east_m, prior_north_m, total_matches=len(good)
            )

        src_pts = np.asarray(
            [pts_uav[m.queryIdx] for m in good], dtype=np.float32
        ).reshape(-1, 1, 2)
        dst_pts = np.asarray(
            [pts_map[m.trainIdx] for m in good], dtype=np.float32
        ).reshape(-1, 1, 2)

        matrix, inlier_mask = self._estimate_similarity(src_pts, dst_pts)
        if matrix is None or inlier_mask is None or not np.all(np.isfinite(matrix)):
            return self._failed_result(
                prior_east_m, prior_north_m, total_matches=len(good)
            )

        inliers = int(inlier_mask.sum())
        inlier_ratio = float(inliers / len(good))
        if inliers < self.min_inliers:
            return self._failed_result(
                prior_east_m,
                prior_north_m,
                total_matches=len(good),
                inliers=inliers,
                inlier_ratio=inlier_ratio,
            )

        inlier_src = src_pts[inlier_mask.ravel() > 0, 0, :]
        span_x = float(np.ptp(inlier_src[:, 0]))
        span_y = float(np.ptp(inlier_src[:, 1]))
        if min(span_x, span_y) < self.min_inlier_span_px:
            return self._failed_result(
                prior_east_m,
                prior_north_m,
                total_matches=len(good),
                inliers=inliers,
                inlier_ratio=inlier_ratio,
            )

        scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
        scale_ok = 1.0 - self.scale_tolerance <= scale <= 1.0 + self.scale_tolerance
        if not scale_ok:
            return self._failed_result(
                prior_east_m,
                prior_north_m,
                total_matches=len(good),
                inliers=inliers,
                inlier_ratio=inlier_ratio,
            )

        h_p, w_p = nadir_patch.shape[:2]
        center_uav = np.array([[[w_p / 2.0, h_p / 2.0]]], dtype=np.float32)
        center_tile = cv2.transform(center_uav, matrix)[0, 0]

        global_px = float(center_tile[0] + off_x)
        global_py = float(center_tile[1] + off_y)
        est_east, est_north = self.ortho_map.pixel_to_enu(global_px, global_py)

        rotation_deg = float(np.rad2deg(np.arctan2(matrix[1, 0], matrix[0, 0])))

        # Conservative isotropic model in metres. It improves with inlier count
        # and degrades when the inlier ratio is low.
        quality = max(0.25, inlier_ratio)
        sigma_px = max(1.5, 12.0 / np.sqrt(max(1, inliers)))
        sigma_m = sigma_px * self.ortho_map.gsd_m_per_px / quality
        covariance = np.eye(2, dtype=np.float64) * (sigma_m**2)

        return MapMatchResult(
            matched=True,
            east_m=est_east,
            north_m=est_north,
            inliers=inliers,
            total_matches=len(good),
            inlier_ratio=inlier_ratio,
            estimated_yaw_deg=rotation_deg,
            covariance_enu=covariance,
        )