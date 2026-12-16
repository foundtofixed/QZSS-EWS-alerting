"""Alert-area ellipses, and fitting them around fire geometry.

QZSS-EWS describes an alert area only as an ellipse: a centre, a semi-major and a
semi-minor axis, and the azimuth of the semi-major axis. This module fits the
smallest such ellipse that still covers a given area, so nobody inside the area is
left out of the alert.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from .frame import LocalFrame


@dataclass(frozen=True)
class Ellipse:
    """An alert-area ellipse on the Earth.

    ``azimuth_deg`` is the bearing of the semi-major axis, clockwise from true
    north, in [0, 180).
    """

    lon: float
    lat: float
    semi_major_m: float
    semi_minor_m: float
    azimuth_deg: float

    @property
    def area_m2(self) -> float:
        return math.pi * self.semi_major_m * self.semi_minor_m

    def frame(self) -> LocalFrame:
        """A metric frame centred on this ellipse."""
        return LocalFrame(self.lon, self.lat)

    def local_polygon(self, frame: LocalFrame, n: int = 96) -> Polygon:
        """This ellipse as a polygon in someone else's metric frame."""
        cx, cy = frame.xy(self.lon, self.lat)
        return Polygon(_ellipse_points(cx, cy, self.semi_major_m, self.semi_minor_m, self.azimuth_deg, n))

    def to_polygon(self, n: int = 96) -> Polygon:
        """This ellipse as a longitude/latitude polygon, for maps."""
        frame = self.frame()
        return frame.to_lonlat(Polygon(_ellipse_points(0.0, 0.0, self.semi_major_m, self.semi_minor_m, self.azimuth_deg, n)))

    def contains(self, lon: float, lat: float) -> bool:
        """Whether a receiver at (lon, lat) is inside this alert area."""
        x, y = self.frame().xy(lon, lat)
        return bool(_inside(np.array([x]), np.array([y]), 0.0, 0.0, self)[0])

    def as_dict(self) -> dict:
        return {
            "lon": self.lon,
            "lat": self.lat,
            "semi_major_m": self.semi_major_m,
            "semi_minor_m": self.semi_minor_m,
            "azimuth_deg": self.azimuth_deg,
        }


def _ellipse_points(cx, cy, a, b, azimuth_deg, n):
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    theta = math.radians(azimuth_deg)
    major = np.array([math.sin(theta), math.cos(theta)])  # unit vector along the semi-major axis
    minor = np.array([math.cos(theta), -math.sin(theta)])
    pts = np.outer(a * np.cos(t), major) + np.outer(b * np.sin(t), minor)
    return pts + np.array([cx, cy])


def _inside(x, y, cx, cy, e: Ellipse):
    """Vectorised: which of the points (x, y), in a frame where the ellipse's
    centre is at (cx, cy), lie inside the ellipse."""
    theta = math.radians(e.azimuth_deg)
    dx, dy = x - cx, y - cy
    u = dx * math.sin(theta) + dy * math.cos(theta)  # along the semi-major axis
    v = dx * math.cos(theta) - dy * math.sin(theta)  # along the semi-minor axis
    return (u / e.semi_major_m) ** 2 + (v / e.semi_minor_m) ** 2 <= 1.0


@dataclass(frozen=True)
class LocalEllipse:
    """An ellipse in a metric frame: centre (cx, cy), semi-axes a >= b, azimuth."""

    cx: float
    cy: float
    a: float
    b: float
    azimuth_deg: float

    @property
    def area(self) -> float:
        return math.pi * self.a * self.b

    def polygon(self, n: int = 96) -> Polygon:
        return Polygon(_ellipse_points(self.cx, self.cy, self.a, self.b, self.azimuth_deg, n))

    def to_ellipse(self, frame: LocalFrame) -> Ellipse:
        lon, lat = frame.lonlat(self.cx, self.cy)
        return Ellipse(float(lon), float(lat), self.a, self.b, self.azimuth_deg)


def minimum_enclosing_ellipse(points: np.ndarray, tol: float = 1e-7, max_iter: int = 20000) -> LocalEllipse:
    """The minimum-area ellipse enclosing a set of 2-D points (Khachiyan's algorithm).

    The result is scaled so that every point is inside it exactly, not just to the
    algorithm's tolerance: an alert must not leave out the edge of the fire.
    """
    p = np.unique(np.asarray(points, dtype=float), axis=0)
    if len(p) == 1:
        return LocalEllipse(float(p[0, 0]), float(p[0, 1]), 1.0, 1.0, 0.0)
    n, d = p.shape
    q = np.vstack([p.T, np.ones(n)])
    u = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        x = q @ (u[:, None] * q.T)
        m = np.einsum("ij,ji->i", q.T @ np.linalg.inv(x), q)
        j = int(np.argmax(m))
        step = (m[j] - d - 1.0) / ((d + 1.0) * (m[j] - 1.0))
        new_u = (1.0 - step) * u
        new_u[j] += step
        done = np.linalg.norm(new_u - u) < tol
        u = new_u
        if done:
            break
    centre = p.T @ u
    a_matrix = np.linalg.inv(p.T @ (u[:, None] * p) - np.outer(centre, centre)) / d
    offsets = p - centre
    worst = float(np.max(np.einsum("ij,jk,ik->i", offsets, a_matrix, offsets)))
    a_matrix = a_matrix / worst
    eigenvalues, eigenvectors = np.linalg.eigh(a_matrix)  # ascending: the first is the major axis
    semi_major = 1.0 / math.sqrt(eigenvalues[0])
    semi_minor = 1.0 / math.sqrt(eigenvalues[1])
    vx, vy = eigenvectors[:, 0]
    azimuth = math.degrees(math.atan2(vx, vy)) % 180.0
    return LocalEllipse(float(centre[0]), float(centre[1]), semi_major, semi_minor, azimuth)


def fit_local(geom: BaseGeometry) -> LocalEllipse:
    """The smallest ellipse covering a geometry already in a metric frame."""
    hull = geom.convex_hull
    if hull.area < 1.0:  # a point or a line: give it a metre of width
        hull = hull.buffer(1.0).convex_hull
    points = shapely.get_coordinates(hull)
    return minimum_enclosing_ellipse(points)


def fit_ellipse(geom: BaseGeometry, margin_m: float = 0.0) -> Ellipse:
    """The smallest alert ellipse covering a longitude/latitude geometry, plus a margin."""
    frame = LocalFrame.around(geom)
    local = frame.to_local(geom)
    if margin_m > 0:
        local = local.buffer(margin_m)
    return fit_local(local).to_ellipse(frame)
