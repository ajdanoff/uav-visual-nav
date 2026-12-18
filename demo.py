from __future__ import annotations

import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import Polygon

from src.uav_visual_nav.camera_geometry import (
    CameraIntrinsics,
    GimbalPose,
    UAVCameraProjector,
)
from src.uav_visual_nav.ekf_fusion import VisualNavEKF
from src.uav_visual_nav.geofence import GeofenceEngine
from src.uav_visual_nav.map_matcher import GeoOrthoMap, OrthoMapMatcher


def build_synthetic_orthomap(size_px: int = 1600, seed: int = 42) -> np.ndarray:
    """Generate a high-detail synthetic aerial orthomosaic at 0.5 m/px."""
    rng = np.random.default_rng(seed)
    canvas = rng.integers(55, 100, size=(size_px, size_px, 3), dtype=np.uint8)
    canvas = cv2.GaussianBlur(canvas, (5, 5), 1.2)

    cv2.line(canvas, (0, 420), (size_px, 510), (195, 195, 188), 22)
    cv2.line(canvas, (520, 0), (610, size_px), (195, 195, 188), 20)
    cv2.line(canvas, (180, 1180), (1450, 1020), (185, 185, 180), 18)
    cv2.line(canvas, (1120, 120), (1180, 1480), (180, 180, 175), 16)

    for _ in range(70):
        x = int(rng.integers(80, size_px - 160))
        y = int(rng.integers(80, size_px - 160))
        w = int(rng.integers(30, 85))
        h = int(rng.integers(30, 85))
        color = tuple(int(c) for c in rng.integers(125, 240, size=3))
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, -1)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (35, 35, 35), 2)

    for _ in range(2800):
        cx = int(rng.integers(12, size_px - 12))
        cy = int(rng.integers(12, size_px - 12))
        r = int(rng.integers(2, 6))
        color = tuple(int(c) for c in rng.integers(30, 225, size=3))
        cv2.circle(canvas, (cx, cy), r, color, -1)

    return canvas


def crop_patch(image: np.ndarray, center_x: int, center_y: int, size: int) -> np.ndarray:
    """Crop a size x size patch, padding with black pixels near map edges."""
    half = size // 2
    x1, y1 = center_x - half, center_y - half
    x2, y2 = x1 + size, y1 + size

    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - image.shape[1])
    pad_bottom = max(0, y2 - image.shape[0])

    if any((pad_left, pad_top, pad_right, pad_bottom)):
        image = cv2.copyMakeBorder(
            image, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        x1 += pad_left
        x2 += pad_left
        y1 += pad_top
        y2 += pad_top

    return image[y1:y2, x1:x2]


def run_simulation() -> None:
    gsd = 0.5  # metres per pixel -> 1600x1600 px covers 800x800 m
    ortho_img = build_synthetic_orthomap(1600, seed=42)
    ortho_map = GeoOrthoMap(
        image=ortho_img,
        gsd_m_per_px=gsd,
        origin_east_m=0.0,
        origin_north_m=800.0,
    )

    intr = CameraIntrinsics(fx=620.0, fy=620.0, cx=320.0, cy=240.0, width=640, height=480)
    projector = UAVCameraProjector(intr)
    matcher = OrthoMapMatcher(ortho_map, backend="akaze", min_inliers=15)

    geofence = GeofenceEngine()
    nfz_poly = Polygon([(430.0, 440.0), (560.0, 440.0), (560.0, 560.0), (430.0, 560.0)])
    geofence.add_zone("NFZ_SUBSTATION_01", nfz_poly, zone_type="NFZ")

    true_e, true_n = 140.0, 220.0
    vio_e, vio_n = true_e, true_n
    ekf = VisualNavEKF(
        init_east_m=true_e,
        init_north_m=true_n,
        init_pos_std_m=2.0,
    )

    rng = np.random.default_rng(123)
    dt = 0.5
    steps = 90  # 45 seconds GNSS-denied flight

    gt_traj, vio_traj, ekf_traj = [], [], []
    vio_errors, ekf_errors = [], []
    match_times_ms: list[float] = []
    accepted_fixes = 0
    rejected_or_failed = 0

    for step in range(steps):
        t = step * dt
        true_ve = 10.5
        true_vn = 8.0 + 3.5 * np.sin(0.14 * t)
        yaw_deg = float(np.rad2deg(np.arctan2(true_ve, true_vn)))

        true_e += true_ve * dt
        true_n += true_vn * dt

        vio_ve = true_ve * 1.12 + 0.65 + float(rng.normal(0.0, 0.25))
        vio_vn = true_vn * 0.88 - 0.55 + float(rng.normal(0.0, 0.25))
        vio_e += vio_ve * dt
        vio_n += vio_vn * dt

        ekf.predict_vio(
            dt_s=dt,
            vio_vel_east_mps=vio_ve,
            vio_vel_north_mps=vio_vn,
            vio_vel_std_mps=2.8,
        )

        if step > 0 and step % 3 == 0:
            t0 = time.perf_counter()
            true_pose = GimbalPose(
                east_m=true_e,
                north_m=true_n,
                alt_agl_m=150.0,
                roll_deg=3.5 * np.sin(0.3 * t),
                pitch_deg=18.0,
                yaw_deg=yaw_deg,
            )

            homography_true = projector.compute_nadir_homography(
                true_pose, target_gsd_m_per_px=gsd, out_size=(320, 320)
            )
            px, py = ortho_map.enu_to_pixel(true_e, true_n)
            true_patch = crop_patch(ortho_img, round(px), round(py), 320)
            raw_oblique = cv2.warpPerspective(
                true_patch, np.linalg.inv(homography_true), (640, 480)
            )

            est_e, est_n = ekf.position_enu
            prior_pose = GimbalPose(
                east_m=est_e,
                north_m=est_n,
                alt_agl_m=150.0,
                roll_deg=true_pose.roll_deg,
                pitch_deg=true_pose.pitch_deg,
                yaw_deg=true_pose.yaw_deg,
            )
            virtual_nadir, _ = projector.warp_to_virtual_nadir(
                raw_oblique,
                prior_pose,
                target_gsd_m_per_px=gsd,
                out_size=(320, 320),
            )

            try:
                match_res = matcher.match_nadir_patch(
                    virtual_nadir,
                    prior_east_m=est_e,
                    prior_north_m=est_n,
                    search_radius_m=130.0,
                )
                if match_res.matched:
                    report = ekf.update_map_match(
                        match_res.east_m,
                        match_res.north_m,
                        match_res.covariance_enu,
                    )
                    if report.accepted:
                        accepted_fixes += 1
                    else:
                        rejected_or_failed += 1
                else:
                    rejected_or_failed += 1
            except ValueError as exc:
                rejected_or_failed += 1
                print(f"Map match skipped: {exc}")

            match_times_ms.append((time.perf_counter() - t0) * 1000.0)

        est_e, est_n = ekf.position_enu
        gt_traj.append((true_e, true_n))
        vio_traj.append((vio_e, vio_n))
        ekf_traj.append((est_e, est_n))
        vio_errors.append(float(np.hypot(vio_e - true_e, vio_n - true_n)))
        ekf_errors.append(float(np.hypot(est_e - true_e, est_n - true_n)))

    gt_arr = np.array(gt_traj)
    vio_arr = np.array(vio_traj)
    ekf_arr = np.array(ekf_traj)

    nfz_hits = geofence.check_trajectory_nfz(
        ekf_traj, corridor_half_width_m=15.0
    )

    mean_latency = float(np.mean(match_times_ms)) if match_times_ms else 0.0
    print(f"Simulation complete ({steps * dt:.1f}s GNSS-denied flight):")
    print(f"  Accepted map-matching fixes : {accepted_fixes}")
    print(f"  Rejected/failed matches     : {rejected_or_failed}")
    print(f"  Mean rectify+match latency  : {mean_latency:.2f} ms")
    print(f"  Final VIO-only drift error  : {vio_errors[-1]:.2f} m")
    print(f"  Final Map-Matched EKF error : {ekf_errors[-1]:.2f} m")
    print(f"  NFZ corridor alerts         : {len(nfz_hits)}")

    out_dir = Path("docs/assets")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gnss_denied_nav_demo.png"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=150)

    ax1.imshow(
        cv2.cvtColor(ortho_img, cv2.COLOR_BGR2RGB),
        extent=[0, 800, 0, 800],
        alpha=0.85,
    )
    nfz_x, nfz_y = nfz_poly.exterior.xy
    ax1.fill(nfz_x, nfz_y, color="red", alpha=0.28, label="No-Fly Zone")
    ax1.plot(nfz_x, nfz_y, color="red", linewidth=1.8)

    ax1.plot(gt_arr[:, 0], gt_arr[:, 1], color="black", linewidth=3.2, label="Ground Truth")
    ax1.plot(gt_arr[:, 0], gt_arr[:, 1], "w-", linewidth=1.4)
    ax1.plot(vio_arr[:, 0], vio_arr[:, 1], "--", color="#ff7f0e", linewidth=2.0, label="VIO Only")
    ax1.plot(ekf_arr[:, 0], ekf_arr[:, 1], "-", color="#00bcd4", linewidth=2.2, label="Map-Matched EKF")

    ax1.set_title("GNSS-Denied UAV Trajectory & Geofence (ENU)")
    ax1.set_xlabel("East (m)")
    ax1.set_ylabel("North (m)")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(True, alpha=0.25)

    time_axis = np.arange(steps) * dt
    ax2.plot(time_axis, vio_errors, "--", color="#ff7f0e", linewidth=2.0, label="VIO-Only Drift")
    ax2.plot(time_axis, ekf_errors, "-", color="#007acc", linewidth=2.2, label="Map-Matched EKF")
    ax2.set_title("Horizontal Position Error (GNSS-Denied)")
    ax2.set_xlabel("Flight Time (s)")
    ax2.set_ylabel("Position Error (m)")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved diagnostic plot to {out_path}")


if __name__ == "__main__":
    run_simulation()
