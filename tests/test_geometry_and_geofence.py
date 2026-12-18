import numpy as np
import pytest
from shapely.geometry import Polygon

from uav_visual_nav.camera_geometry import (
    CameraIntrinsics,
    GimbalPose,
    UAVCameraProjector,
)
from uav_visual_nav.geofence import (
    GeofenceEngine,
    GeoLocalConverter,
    confidence_radius,
)


def test_nadir_center_pixel_projects_directly_under_uav() -> None:
    intr = CameraIntrinsics(800.0, 800.0, 512.0, 384.0, 1024, 768)
    projector = UAVCameraProjector(intr)
    pose = GimbalPose(150.0, 300.0, 200.0, yaw_deg=45.0)

    east, north = projector.pixel_to_enu(512.0, 384.0, pose)
    assert east == pytest.approx(150.0, abs=1e-5)
    assert north == pytest.approx(300.0, abs=1e-5)


@pytest.mark.parametrize(
    ("yaw_deg", "expected_east", "expected_north"),
    [
        (0.0, 0.0, 100.0),
        (90.0, 100.0, 0.0),
        (180.0, 0.0, -100.0),
        (270.0, -100.0, 0.0),
    ],
)
def test_pitch_follows_heading(
    yaw_deg: float,
    expected_east: float,
    expected_north: float,
) -> None:
    intr = CameraIntrinsics(1000.0, 1000.0, 500.0, 500.0, 1000, 1000)
    projector = UAVCameraProjector(intr)
    pose = GimbalPose(0.0, 0.0, 100.0, pitch_deg=45.0, yaw_deg=yaw_deg)

    east, north = projector.pixel_to_enu(500.0, 500.0, pose)
    assert east == pytest.approx(expected_east, abs=1e-4)
    assert north == pytest.approx(expected_north, abs=1e-4)


def test_round_trip_ground_point() -> None:
    intr = CameraIntrinsics(900.0, 900.0, 320.0, 240.0, 640, 480)
    projector = UAVCameraProjector(intr)
    pose = GimbalPose(10.0, 20.0, 80.0, roll_deg=3.0, pitch_deg=5.0, yaw_deg=30.0)

    east, north = 18.0, 26.0
    u, v = projector.enu_to_pixel(east, north, pose)
    east_back, north_back = projector.pixel_to_enu(u, v, pose)
    assert east_back == pytest.approx(east, abs=1e-6)
    assert north_back == pytest.approx(north, abs=1e-6)


def test_virtual_nadir_centres_ground_point_under_uav() -> None:
    intr = CameraIntrinsics(600.0, 600.0, 320.0, 240.0, 640, 480)
    projector = UAVCameraProjector(intr)
    pose = GimbalPose(0.0, 0.0, 120.0, roll_deg=5.0, pitch_deg=25.0, yaw_deg=30.0)
    gsd = 0.5
    out_size = (256, 256)

    dummy_img = np.full((480, 640, 3), 128, dtype=np.uint8)
    warped, homography = projector.warp_to_virtual_nadir(
        dummy_img, pose, target_gsd_m_per_px=gsd, out_size=out_size
    )

    assert warped.shape == (256, 256, 3)
    assert homography.shape == (3, 3)

    # The ground point directly under the UAV must map to the patch centre.
    u, v = projector.enu_to_pixel(pose.east_m, pose.north_m, pose)
    projected = homography @ np.array([u, v, 1.0])
    assert projected[0] / projected[2] == pytest.approx(128.0, abs=1e-3)
    assert projected[1] / projected[2] == pytest.approx(128.0, abs=1e-3)

    # A point 10 m East must land 10 / GSD pixels right of centre.
    u_e, v_e = projector.enu_to_pixel(pose.east_m + 10.0, pose.north_m, pose)
    projected_e = homography @ np.array([u_e, v_e, 1.0])
    assert projected_e[0] / projected_e[2] == pytest.approx(148.0, abs=1e-3)


def test_geofence_uncertainty_buffer_and_trajectory_check() -> None:
    engine = GeofenceEngine()
    nfz = Polygon([(100.0, 100.0), (200.0, 100.0), (200.0, 200.0), (100.0, 200.0)])
    engine.add_zone("nfz_substation", nfz, zone_type="NFZ")

    assert engine.check_point_with_uncertainty(97.0, 150.0, sigma_m=0.0) == []
    violations = engine.check_point_with_uncertainty(97.0, 150.0, sigma_m=5.0)
    assert len(violations) == 1
    assert violations[0].zone_id == "nfz_substation"
    assert not violations[0].is_inside

    traj_violations = engine.check_trajectory_nfz(
        [(50.0, 150.0), (250.0, 150.0)], corridor_half_width_m=5.0
    )
    assert len(traj_violations) == 1


def test_trajectory_near_miss_does_not_violate() -> None:
    engine = GeofenceEngine()
    nfz = Polygon([(100.0, 100.0), (200.0, 100.0), (200.0, 200.0), (100.0, 200.0)])
    engine.add_zone("nfz", nfz)

    result = engine.check_trajectory_nfz(
        [(50.0, 80.0), (250.0, 80.0)], corridor_half_width_m=5.0
    )
    assert result == []


def test_trajectory_corridor_touches_zone() -> None:
    engine = GeofenceEngine()
    nfz = Polygon([(100.0, 100.0), (200.0, 100.0), (200.0, 200.0), (100.0, 200.0)])
    engine.add_zone("nfz", nfz)

    result = engine.check_trajectory_nfz(
        [(50.0, 97.0), (250.0, 97.0)], corridor_half_width_m=5.0
    )
    assert len(result) == 1


def test_duplicate_waypoints_are_safe() -> None:
    engine = GeofenceEngine()
    nfz = Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)])
    engine.add_zone("nfz", nfz)
    assert engine.check_trajectory_nfz([(5.0, 5.0), (5.0, 5.0)], 2.0) == []


def test_altitude_filter_skips_zone_above_uav() -> None:
    engine = GeofenceEngine()
    nfz = Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)])
    engine.add_zone("high_nfz", nfz, min_alt_m=100.0, max_alt_m=120.0)

    assert engine.check_point_with_uncertainty(5.0, 5.0, altitude_m=50.0) == []
    assert len(engine.check_point_with_uncertainty(5.0, 5.0, altitude_m=110.0)) == 1


def test_confidence_radius_95() -> None:
    assert confidence_radius(5.0, 0.95) == pytest.approx(12.2385, abs=0.001)
    assert confidence_radius(0.0, 0.95) == 0.0
    with pytest.raises(ValueError):
        confidence_radius(5.0, 1.0)


def test_wgs84_enu_roundtrip_and_scale() -> None:
    conv = GeoLocalConverter(ref_lat=55.0302, ref_lon=82.9204)
    e, n = conv.wgs84_to_enu(55.0350, 82.9280)

    assert e == pytest.approx(485.93, abs=2.0)
    assert n == pytest.approx(534.38, abs=2.0)

    lat_back, lon_back = conv.enu_to_wgs84(e, n)
    assert lat_back == pytest.approx(55.0350, abs=1e-6)
    assert lon_back == pytest.approx(82.9280, abs=1e-6)


def test_invalid_footprint_raises() -> None:
    with pytest.raises(ValueError):
        GeofenceEngine.compute_footprint_overlap(
            np.array([[0.0, 0.0], [1.0, 1.0]]),
            np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]),
        )
