from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon
from shapely.prepared import PreparedGeometry, prep

PolygonLike: TypeAlias = Polygon


def confidence_radius(sigma_m: float, confidence: float = 0.95) -> float:
    """
    Radius containing the given probability mass of a circular 2D Gaussian.

    The radial error follows a Rayleigh distribution, so:
        r = sigma * sqrt(-2 * ln(1 - confidence))
    For 95% this gives 2.4477 * sigma.
    """
    if sigma_m < 0.0:
        raise ValueError("sigma_m must be non-negative")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if sigma_m == 0.0:
        return 0.0
    return float(sigma_m * math.sqrt(-2.0 * math.log(1.0 - confidence)))


class GeoLocalConverter:
    """Convert WGS84 (lat, lon) <-> local metric ENU (East, North)."""

    def __init__(self, ref_lat: float, ref_lon: float) -> None:
        self.ref_lat = ref_lat
        self.ref_lon = ref_lon
        # Azimuthal equidistant preserves distance from the reference point.
        enu_proj = (
            f"+proj=aeqd +lat_0={ref_lat} +lon_0={ref_lon} "
            "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
        )
        self._to_enu = Transformer.from_crs("EPSG:4326", enu_proj, always_xy=True)
        self._to_wgs84 = Transformer.from_crs(enu_proj, "EPSG:4326", always_xy=True)

    def wgs84_to_enu(self, lat: float, lon: float) -> tuple[float, float]:
        east, north = self._to_enu.transform(lon, lat)
        return float(east), float(north)

    def enu_to_wgs84(self, east_m: float, north_m: float) -> tuple[float, float]:
        lon, lat = self._to_wgs84.transform(east_m, north_m)
        return float(lat), float(lon)


@dataclass(frozen=True)
class GeofenceViolation:
    zone_id: str
    zone_type: str
    distance_m: float
    overlap_area_m2: float
    is_inside_or_intersecting: bool
    is_inside: bool = False


@dataclass(frozen=True)
class _ZoneRecord:
    zone_type: str
    polygon: Polygon
    prepared: PreparedGeometry
    min_alt_m: float
    max_alt_m: float


class GeofenceEngine:
    """Spatial safety checks on Shapely geometries in local ENU metres."""

    def __init__(self) -> None:
        self._zones: dict[str, _ZoneRecord] = {}

    def add_zone(
        self,
        zone_id: str,
        polygon_enu: Polygon,
        zone_type: str = "NFZ",
        min_alt_m: float = -math.inf,
        max_alt_m: float = math.inf,
    ) -> None:
        if min_alt_m > max_alt_m:
            raise ValueError("min_alt_m must not exceed max_alt_m")
        if polygon_enu.is_empty:
            raise ValueError(f"Zone {zone_id!r} is empty")

        if not polygon_enu.is_valid:
            polygon_enu = polygon_enu.buffer(0)

        if polygon_enu.is_empty:
            raise ValueError(f"Zone {zone_id!r} is empty after geometry repair")
        if polygon_enu.geom_type not in ("Polygon", "MultiPolygon"):
            raise ValueError(
                f"Zone {zone_id!r} has unsupported geometry: {polygon_enu.geom_type}"
            )

        self._zones[zone_id] = _ZoneRecord(
            zone_type=zone_type,
            polygon=polygon_enu,
            prepared=prep(polygon_enu),
            min_alt_m=float(min_alt_m),
            max_alt_m=float(max_alt_m),
        )

    @staticmethod
    def _altitude_overlaps(record: _ZoneRecord, altitude_m: float | None) -> bool:
        if altitude_m is None:
            return True
        return record.min_alt_m <= altitude_m <= record.max_alt_m

    @staticmethod
    def _safe_intersection_area(a, b) -> float:  # type: ignore[no-untyped-def]
        if not a.intersects(b):
            return 0.0
        try:
            return float(a.intersection(b).area)
        except Exception:  # noqa: BLE001
            # Invalid inputs are rejected earlier; this is a last-resort guard.
            return 0.0

    def check_point_with_uncertainty(
        self,
        east_m: float,
        north_m: float,
        sigma_m: float = 0.0,
        zone_type_filter: str | None = None,
        confidence: float = 0.95,
        altitude_m: float | None = None,
    ) -> list[GeofenceViolation]:
        """Check a position with a circular error region against registered zones."""
        radius = confidence_radius(sigma_m, confidence)
        pt = Point(east_m, north_m)
        query_geom = pt.buffer(radius) if radius > 0.0 else pt

        violations: list[GeofenceViolation] = []
        for zone_id, record in self._zones.items():
            if zone_type_filter and record.zone_type != zone_type_filter:
                continue
            if not self._altitude_overlaps(record, altitude_m):
                continue

            intersects = bool(record.prepared.intersects(query_geom))
            if not intersects:
                continue

            is_inside = bool(record.polygon.contains(pt))
            distance = 0.0 if is_inside else float(record.polygon.distance(pt))
            overlap = (
                self._safe_intersection_area(record.polygon, query_geom)
                if radius > 0.0
                else 0.0
            )
            violations.append(
                GeofenceViolation(
                    zone_id=zone_id,
                    zone_type=record.zone_type,
                    distance_m=distance,
                    overlap_area_m2=overlap,
                    is_inside_or_intersecting=True,
                    is_inside=is_inside,
                )
            )
        return violations

    def check_trajectory_nfz(
        self,
        waypoints_enu: Iterable[tuple[float, float]],
        corridor_half_width_m: float = 10.0,
        altitude_m: float | None = None,
    ) -> list[GeofenceViolation]:
        """Check a buffered trajectory against No-Fly Zones."""
        if corridor_half_width_m < 0.0:
            raise ValueError("corridor_half_width_m must be non-negative")

        raw = list(waypoints_enu)
        if len(raw) < 2:
            return []

        clean = [raw[0]]
        for point in raw[1:]:
            if point != clean[-1]:
                clean.append(point)
        if len(clean) < 2:
            return []

        line = LineString(clean)
        corridor = (
            line.buffer(corridor_half_width_m, cap_style="flat")
            if corridor_half_width_m > 0.0
            else line
        )

        violations: list[GeofenceViolation] = []
        for zone_id, record in self._zones.items():
            if record.zone_type != "NFZ":
                continue
            if not self._altitude_overlaps(record, altitude_m):
                continue
            if not record.prepared.intersects(corridor):
                continue

            overlap = self._safe_intersection_area(record.polygon, corridor)
            violations.append(
                GeofenceViolation(
                    zone_id=zone_id,
                    zone_type=record.zone_type,
                    distance_m=float(record.polygon.distance(line)),
                    overlap_area_m2=overlap,
                    is_inside_or_intersecting=True,
                )
            )
        return violations

    @staticmethod
    def compute_footprint_overlap(
        footprint_a_enu: np.ndarray,
        footprint_b_enu: np.ndarray,
    ) -> float:
        """Return intersection area divided by the area of footprint B."""
        a = np.asarray(footprint_a_enu, dtype=np.float64)
        b = np.asarray(footprint_b_enu, dtype=np.float64)
        for name, arr in (("A", a), ("B", b)):
            if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
                raise ValueError(f"Footprint {name} must have shape (N, 2), N >= 3")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Footprint {name} contains non-finite values")

        poly_a = Polygon(a)
        poly_b = Polygon(b)
        if poly_a.is_empty or poly_b.is_empty:
            return 0.0
        if not poly_a.is_valid or not poly_b.is_valid:
            raise ValueError("Footprint polygon is invalid")
        if poly_b.area <= 1e-6:
            return 0.0

        return float(
            GeofenceEngine._safe_intersection_area(poly_a, poly_b) / poly_b.area
        )
