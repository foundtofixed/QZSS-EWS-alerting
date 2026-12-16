"""Where the fire could be a few minutes from now.

The forecast sweeps the current fire area along its direction of travel. The sweep
reaches ``speed x horizon`` metres, and fans out by ``half_angle_deg`` on either
side of the bearing, because a fire front widens as well as advances. Formally it
is the Minkowski sum of the fire polygon with a triangle (a segment when the half
angle is zero).
"""

from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry


def spread_distance_m(speed_kmh: float, horizon_min: float) -> float:
    """How far a front moving at ``speed_kmh`` travels in ``horizon_min`` minutes."""
    return speed_kmh * 1000.0 * horizon_min / 60.0


def _kernel(bearing_deg: float, distance_m: float, half_angle_deg: float) -> np.ndarray:
    """The vertices of the convex shape the fire polygon is swept by."""
    def offset(bearing):
        b = math.radians(bearing)
        return [distance_m * math.sin(b), distance_m * math.cos(b)]

    if half_angle_deg <= 0:
        return np.array([[0.0, 0.0], offset(bearing_deg)])
    # A circular-sector kernel, approximated by its chord points.
    angles = np.linspace(bearing_deg - half_angle_deg, bearing_deg + half_angle_deg, 5)
    return np.array([[0.0, 0.0]] + [offset(a) for a in angles])


def _rings(geom: BaseGeometry):
    polygons = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
    for polygon in polygons:
        yield polygon.exterior
        yield from polygon.interiors


def swept_area(
    fire_local: BaseGeometry,
    bearing_deg: float,
    distance_m: float,
    half_angle_deg: float = 20.0,
    simplify_m: float = 15.0,
) -> BaseGeometry:
    """The fire area swept along ``bearing_deg`` for ``distance_m``, in a metric frame.

    The result contains the fire itself, so it is the whole area under threat
    within the forecast horizon.
    """
    fire = fire_local.simplify(simplify_m, preserve_topology=True) if simplify_m > 0 else fire_local
    if distance_m <= 0:
        return fire
    kernel = _kernel(bearing_deg, distance_m, half_angle_deg)
    pieces = [fire]
    for ring in _rings(fire):
        coords = np.asarray(ring.coords)
        a, b = coords[:-1], coords[1:]
        # Each edge swept by the kernel is the convex hull of the edge's two ends
        # moved by every kernel vertex.
        clouds = np.concatenate([a[:, None, :] + kernel[None], b[:, None, :] + kernel[None]], axis=1)
        pieces.extend(shapely.convex_hull(shapely.multipoints(clouds)))
    return shapely.union_all(pieces).buffer(0)


def threat_area(
    fire_local: BaseGeometry,
    bearing_deg: float,
    speed_kmh: float,
    horizon_min: float,
    half_angle_deg: float = 20.0,
    margin_m: float = 200.0,
) -> BaseGeometry:
    """The area an alert should cover: the fire, its forecast spread, and a margin."""
    distance = spread_distance_m(speed_kmh, horizon_min)
    area = swept_area(fire_local, bearing_deg, distance, half_angle_deg)
    return area.buffer(margin_m) if margin_m > 0 else area


def as_polygonal(geom: BaseGeometry) -> BaseGeometry:
    """Keep only the polygons of a geometry (intersections can leave lines and points)."""
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    parts = [g for g in getattr(geom, "geoms", []) if isinstance(g, (Polygon, MultiPolygon))]
    return shapely.union_all(parts) if parts else Polygon()
