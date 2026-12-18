import cv2
import numpy as np
import pytest

from uav_visual_nav.camera_geometry import (
    CameraIntrinsics,
    GimbalPose,
    UAVCameraProjector,
)
from uav_visual_nav.ekf_fusion import VisualNavEKF
from uav_visual_nav.map_matcher import GeoOrthoMap, OrthoMapMatcher


def _make_textured_orthomap(size_px: int = 1200, seed: int = 42) -> np.ndarray:
    """Create a rich synthetic aerial terrain map with roads, buildings, and textures."""
    rng = np.random.default_rng(seed)
    base = rng.integers(55, 115, size=(size_px, size_px, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), 12)

    # Roads and intersections.
    cv2.line(base, (0, 350), (size_px, 420), (195, 195, 190), 18)
    cv2.line(base, (480, 0), (540, size_px), (195, 195, 190), 16)
    cv2.line(base, (150, 850), (1050, 780), (180, 180, 175), 14)

    # Buildings and landmarks.
    for _ in range(45):
        x = int(rng.integers(60, size_px - 140))
        y = int(rng.integers(60, size_px - 140))
        w = int(rng.integers(25, 75))
        h = int(rng.integers(25, 75))
        color = tuple(int(c) for c in rng.integers(120, 235, size=3))
        cv2.rectangle(base, (x, y), (x + w, y + h), color, -1)
        cv2.rectangle(base, (x, y), (x + w, y + h), (35, 35, 35), 2)

    # Fine foliage/field micro-features for keypoint extraction.
    for _ in range(1800):
        cx = int(rng.integers(10, size_px - 10))
        cy = int(rng.integers(10, size_px - 10))
        r = int(rng.integers(2, 6))
        color = tuple(int(c) for c in rng.integers(30, 220, size=3))
        cv2.circle(base, (cx, cy), r, color, -1)

    return base


@pytest.mark.integration
def test_ortho_matcher_recovers_true_uav_position_from_oblique_frame() -> None:
    gsd = 0.5  # 0.5 m/px -> 1200x1200 px covers 600x600 m.
    ortho_img = _make_textured_orthomap(1200, seed=7)
    ortho_map = GeoOrthoMap(
        image=ortho_img,
        gsd_m_per_px=gsd,
        origin_east_m=0.0,
        origin_north_m=600.0,
    )

    intr = CameraIntrinsics(
        fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480
    )
    projector = UAVCameraProjector(intr)

    true_pose = GimbalPose(
        east_m=260.0,
        north_m=340.0,
        alt_agl_m=140.0,
        roll_deg=3.0,
        pitch_deg=18.0,
        yaw_deg=35.0,
    )

    homography_uav_to_nadir = projector.compute_nadir_homography(
        true_pose, target_gsd_m_per_px=gsd, out_size=(320, 320)
    )

    px, py = ortho_map.enu_to_pixel(true_pose.east_m, true_pose.north_m)
    x0 = round(px) - 160
    y0 = round(py) - 160
    true_nadir = ortho_img[y0 : y0 + 320, x0 : x0 + 320]
    assert true_nadir.shape[:2] == (320, 320)

    raw_uav_frame = cv2.warpPerspective(
        true_nadir,
        np.linalg.inv(homography_uav_to_nadir),
        (640, 480),
    )

    drifted_pose = GimbalPose(
        east_m=292.0,
        north_m=318.0,
        alt_agl_m=140.0,
        roll_deg=3.0,
        pitch_deg=18.0,
        yaw_deg=35.0,
    )

    rectified_nadir, _ = projector.warp_to_virtual_nadir(
        raw_uav_frame,
        drifted_pose,
        target_gsd_m_per_px=gsd,
        out_size=(320, 320),
    )

    matcher = OrthoMapMatcher(ortho_map, backend="akaze", min_inliers=15)
    result = matcher.match_nadir_patch(
        rectified_nadir,
        prior_east_m=drifted_pose.east_m,
        prior_north_m=drifted_pose.north_m,
        search_radius_m=120.0,
    )

    assert result.matched is True
    assert result.inliers >= 15
    assert result.east_m == pytest.approx(260.0, abs=2.5)
    assert result.north_m == pytest.approx(340.0, abs=2.5)


def test_ekf_fuses_vio_drift_and_rejects_outlier_matches() -> None:
    ekf = VisualNavEKF(
        init_east_m=100.0,
        init_north_m=100.0,
        init_pos_std_m=2.0,
    )

    # 20 s of flight East at 10 m/s, while VIO reports 11.5 m/s.
    for _ in range(20):
        ekf.predict_vio(
            dt_s=1.0,
            vio_vel_east_mps=11.5,
            vio_vel_north_mps=0.5,
            vio_vel_std_mps=1.5,
        )

    drifted_e, drifted_n = ekf.position_enu
    assert drifted_e > 320.0
    assert drifted_n > 100.0

    outlier_report = ekf.update_map_match(
        meas_east_m=800.0,
        meas_north_m=600.0,
        meas_cov_enu=np.eye(2) * 4.8,
    )
    assert outlier_report.accepted is False

    valid_report = ekf.update_map_match(
        meas_east_m=300.5,
        meas_north_m=99.5,
        meas_cov_enu=np.eye(2) * 3.8,
    )
    assert valid_report.accepted is True

    corr_e, corr_n = ekf.position_enu
    assert abs(corr_e - 300.0) < 5.0
    assert abs(corr_n - 100.0) < 4.0

def test_match_returns_correct_north_offset():
    # Синтетическая карта с текстурой
    rng = np.random.default_rng(0)
    map_img = rng.integers(0, 255, (600, 600), dtype=np.uint8)

    ortho = GeoOrthoMap(
        image=map_img,
        gsd_m_per_px=0.5,
        origin_east_m=0.0,
        origin_north_m=300.0,
    )
    matcher = OrthoMapMatcher(ortho, backend="orb")

    # Патч вырезан из карты со смещением 40 px вправо и 30 px вниз
    patch = map_img[200:328, 250:378]
    result = matcher.match_nadir_patch(
        patch,
        prior_east_m=125.0,
        prior_north_m=200.0,
        search_radius_m=80.0,
    )

    assert result.matched
    assert result.east_m == pytest.approx(157.0, abs=1.0)
    assert result.north_m == pytest.approx(168.0, abs=1.0)

def test_blank_patch_does_not_match():
    ortho = GeoOrthoMap(np.zeros((300, 300), np.uint8), 0.5, 0.0, 0.0)
    matcher = OrthoMapMatcher(ortho, backend="orb")
    result = matcher.match_nadir_patch(
        np.zeros((128, 128), np.uint8), 50.0, 50.0, 60.0
    )
    assert not result.matched
    assert result.inliers == 0

def test_prior_outside_map_raises():
    ortho = GeoOrthoMap(np.zeros((100, 100), np.uint8), 0.5, 0.0, 0.0)
    with pytest.raises(ValueError):
        ortho.extract_search_tile(1000.0, 1000.0, 50.0)
