"""Evacuation zones: an ellipse and the direction everyone in it should go.

Different stretches of a fire front need different directions: people on one flank
go one way, people on the other flank the other way. So an alert is split into
zones across the front, and each zone's message carries its own evacuation
direction. Everyone in a zone moves the same way, in parallel, so nobody is sent
back towards the fire to reach a shared point. Each receiver's own waypoint is
where it leaves the alert area, plus a safety distance (see ``guidance``).

The sender chooses each direction knowing how the fire is forecast to move. It
simulates a receiver at every point of the zone following the direction at
``evac_speed_kmh``, and keeps the direction for which every simulated receiver gets
clear without being in the fire's path at any moment. Moving people into the path
of an incoming fire is what must never happen, so a zone with no such direction is
marked unsafe, with a count of the receivers at risk.

Burnt ground cannot burn again. The danger at time ``t`` is the ground the fire may
reach by then (the fire swept ``speed x t`` along its bearing, see ``forecast``),
widened by a margin for the flames at its edge, but not the ground deep inside the
area that has already burnt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from .camf import sendable_headings
from .ellipse import Ellipse, LocalEllipse, _inside
from .forecast import spread_distance_m, swept_area
from .frame import LocalFrame


@dataclass(frozen=True)
class Refuge:
    """Unburnable ground to shelter in when getting away in time is impossible:
    a large asphalt car park, say. Safer than staying in forest, but a last resort:
    getting away from the fire is always preferred."""

    lon: float
    lat: float
    name: str = ""


@dataclass(frozen=True)
class Profile:
    """Who an alert's instructions are for.

    Different receivers need different messages: they move at different speeds,
    and have different fallbacks when they cannot get clear in time. A fire truck
    with crew protection can fall back on its burnover protocol. A vehicle without
    one may have to risk leaving, or make for a refuge.
    """

    name: str
    speed_kmh: float
    shelter_in_vehicle: bool = False  # can fall back on a burnover protocol


ON_FOOT = Profile("on foot", 5.0)
VEHICLE = Profile("vehicle", 30.0)
FIRE_TRUCK = Profile("fire truck with crew protection", 30.0, shelter_in_vehicle=True)


@dataclass(frozen=True)
class Zone:
    """One alert message: an ellipse and the instruction for everyone inside it.

    ``kind`` is ``"escape"`` (go ``heading_deg`` until clear of the alert area) or
    ``"refuge"`` (go to the refuge at ``target_lon``, ``target_lat``).
    """

    ellipse: Ellipse
    kind: str
    heading_deg: float  # the way to go from the zone's centre, clockwise from true north
    target_lon: float  # escape: where a receiver at the zone's centre gets clear; refuge: the refuge
    target_lat: float
    safe: bool  # every checked receiver gets clear (or to the refuge) without meeting the fire
    receivers_checked: int
    unsafe_receivers: int
    at_fire_edge: int  # receivers already within the fire's edge margin: no message can help them
    longest_trip_min: float
    fallback: str | None = None  # for receivers who cannot get clear: "burnover protocol", say


class FireMotion:
    """The fire's forecast danger area over time, in a metric frame.

    The danger area is computed for every ``step_min`` minutes up to
    ``max_min``. Beyond ``max_min`` the forecast is not trusted, so anyone still
    travelling then counts as at risk.
    """

    def __init__(self, fire_local: BaseGeometry, bearing_deg: float, speed_kmh: float,
                 half_angle_deg: float, margin_m: float, step_min: float = 2.0,
                 max_min: float = 60.0) -> None:
        self.step_min = step_min
        self.max_min = max_min
        self.burnt_safe = fire_local.buffer(-margin_m) if margin_m > 0 else fire_local
        shapely.prepare(self.burnt_safe)
        simplified = fire_local.simplify(20.0, preserve_topology=True)
        self.extents = []
        for k in range(int(max_min / step_min) + 1):
            reach = spread_distance_m(speed_kmh, k * step_min)
            extent = swept_area(simplified, bearing_deg, reach, half_angle_deg, simplify_m=0)
            extent = extent.buffer(margin_m) if margin_m > 0 else extent
            shapely.prepare(extent)
            self.extents.append(extent)

    def dangerous(self, x: np.ndarray, y: np.ndarray, minutes: np.ndarray) -> np.ndarray:
        """Whether each point (x, y) is in the fire's path ``minutes`` from now."""
        x, y, minutes = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(minutes, float))
        # The extent at the end of each step covers everything during it.
        k = np.ceil(minutes / self.step_min).astype(int)
        result = k > len(self.extents) - 1
        for i in np.unique(k[~result]):
            sel = k == i
            result[sel] = shapely.contains_xy(self.extents[i], x[sel], y[sel])
        return result & ~shapely.contains_xy(self.burnt_safe, x, y)


def _sample(ellipse: LocalEllipse, count: int = 60):
    """A grid of points inside an ellipse."""
    spacing = math.sqrt(ellipse.area / count)
    polygon = ellipse.polygon()
    minx, miny, maxx, maxy = polygon.bounds
    gx, gy = np.meshgrid(np.arange(minx + spacing / 2, maxx, spacing), np.arange(miny + spacing / 2, maxy, spacing))
    gx, gy = gx.ravel(), gy.ravel()
    keep = shapely.contains_xy(polygon, gx, gy)
    return gx[keep], gy[keep]


def assign_zone(x, y, zones: list[LocalEllipse]) -> np.ndarray:
    """The receiver's rule: of the zones a point is inside, the one with the nearest
    centre. -1 where a point is in none."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    best = np.full(x.shape, -1)
    best_d = np.full(x.shape, np.inf)
    for i, z in enumerate(zones):
        inside = _inside(x, y, z.cx, z.cy, Ellipse(0, 0, z.a, z.b, z.azimuth_deg))
        d = np.hypot(x - z.cx, y - z.cy)
        better = inside & (d < best_d)
        best[better] = i
        best_d[better] = d[better]
    return best


def _exit_distances(zones: list[LocalEllipse], px, py, heading_deg, safety_m, step_m, max_m):
    """How far each receiver travels along ``heading_deg`` to get ``safety_m`` past the
    edge of every zone ellipse: the receiver's own rule."""
    ux, uy = math.sin(math.radians(heading_deg)), math.cos(math.radians(heading_deg))
    s = np.arange(0.0, max_m + step_m, step_m)
    x = px[:, None] + s[None, :] * ux
    y = py[:, None] + s[None, :] * uy
    inside = np.zeros(x.shape, dtype=bool)
    for z in zones:
        inside |= _inside(x, y, z.cx, z.cy, Ellipse(0, 0, z.a, z.b, z.azimuth_deg))
    # The last point still inside, then the safety distance.
    last_inside = np.where(inside.any(axis=1), inside.shape[1] - 1 - np.argmax(inside[:, ::-1], axis=1), 0)
    return s[last_inside] + step_m + safety_m


def _check_heading(zones, motion, px, py, heading_deg, evac_speed_kmh, safety_m):
    """For receivers at (px, py) following ``heading_deg``: which get clear without
    meeting the fire, and each trip's length in minutes."""
    exit_m = _exit_distances(zones, px, py, heading_deg, safety_m, 50.0, 30_000.0)
    trip_min = exit_m / spread_distance_m(evac_speed_kmh, 1.0)
    metres_per_step = spread_distance_m(evac_speed_kmh, 1.0)  # check every minute of travel
    steps = int(math.ceil(trip_min.max())) + 1 if len(trip_min) else 1
    t = np.minimum(np.arange(steps, dtype=float)[None, :], trip_min[:, None])
    s = t * metres_per_step
    ux, uy = math.sin(math.radians(heading_deg)), math.cos(math.radians(heading_deg))
    x = px[:, None] + s * ux
    y = py[:, None] + s * uy
    met_fire = motion.dangerous(x, y, t).any(axis=1)
    return ~met_fire, trip_min


def _check_target(motion, px, py, wx, wy, evac_speed_kmh, arrive_m=100.0):
    """For receivers at (px, py) going straight to a refuge at (wx, wy): which arrive
    without meeting the fire, and each trip's length in minutes. The refuge itself
    cannot burn, so the last ``arrive_m`` of the trip is not checked."""
    dist = np.maximum(np.hypot(wx - px, wy - py) - arrive_m, 0.0)
    trip_min = dist / spread_distance_m(evac_speed_kmh, 1.0)
    steps = int(math.ceil(trip_min.max())) + 1 if len(trip_min) else 1
    t = np.minimum(np.arange(steps, dtype=float)[None, :], trip_min[:, None])
    frac = np.divide(t, trip_min[:, None], out=np.zeros_like(t), where=trip_min[:, None] > 0)
    full = np.hypot(wx - px, wy - py)[:, None]
    along = np.divide(dist[:, None] * frac, full, out=np.zeros_like(t), where=full > 0)
    x = px[:, None] + (wx - px[:, None]) * along
    y = py[:, None] + (wy - py[:, None]) * along
    return ~motion.dangerous(x, y, t).any(axis=1), trip_min


def choose_directions(
    zones: list[LocalEllipse],
    motion: FireMotion,
    bearing_deg: float,
    frame: LocalFrame,
    evac_speed_kmh: float = 5.0,
    safety_m: float = 300.0,
    refuges: list[Refuge] | None = None,
    shelter_in_vehicle: bool = False,
    avoid_deg: float = 45.0,
) -> list[Zone]:
    """Choose an instruction for each zone, and check it is safe to send.

    Each zone gets the escape direction that leaves the fewest receivers at risk.
    If that still leaves some at risk and a refuge does better, the zone is sent to
    the refuge instead.
    """
    # Receivers to check: points of each zone, minus those deep in burnt ground and
    # those already at the fire's edge (counted, but no instruction can help them).
    xs, ys = zip(*(_sample(z) for z in zones))
    px, py = np.concatenate(xs), np.concatenate(ys)
    burnt = shapely.contains_xy(motion.burnt_safe, px, py)
    px, py = px[~burnt], py[~burnt]
    owner = assign_zone(px, py, zones)
    edge = motion.dangerous(px, py, np.zeros_like(px))
    refuge_xy = [frame.xy(r.lon, r.lat) for r in (refuges or [])]

    def sideways(heading):
        off = abs((heading - bearing_deg + 180.0) % 360.0 - 180.0)
        return avoid_deg <= off <= 180.0 - avoid_deg

    result = []
    for i, z in enumerate(zones):
        # Directions are tried to the sides of the fire's path, never ahead of it or
        # back towards it, and only those a CAMF message can carry for this zone.
        side_headings = [h for h in sendable_headings(z.azimuth_deg) if sideways(h)]
        mine = owner == i
        at_edge = int((mine & edge).sum())
        zx, zy = px[mine & ~edge], py[mine & ~edge]
        best = None
        for heading in side_headings:
            if len(zx):
                ok, trip = _check_heading(zones, motion, zx, zy, heading, evac_speed_kmh, safety_m)
                key = (int((~ok).sum()), float(trip.max()))
            else:
                key = (0, 0.0)
            if best is None or key < best[0]:
                best = (key, "escape", heading, None)
        if best[0][0] > 0:  # some cannot get away in time: would a refuge do better?
            for (rx, ry) in refuge_xy:
                ok, trip = _check_target(motion, zx, zy, rx, ry, evac_speed_kmh)
                key = (int((~ok).sum()), float(trip.max()))
                if key[0] < best[0][0]:
                    best = (key, "refuge", math.degrees(math.atan2(rx - z.cx, ry - z.cy)) % 360.0, (rx, ry))
        (unsafe, longest), kind, heading, target = best
        if target is None:
            reach = float(_exit_distances(zones, np.array([z.cx]), np.array([z.cy]), heading, safety_m, 50.0, 30_000.0)[0])
            target = (z.cx + reach * math.sin(math.radians(heading)), z.cy + reach * math.cos(math.radians(heading)))
        tlon, tlat = frame.lonlat(*target)
        fallback = "burnover protocol" if (unsafe or at_edge) and shelter_in_vehicle else None
        result.append(Zone(z.to_ellipse(frame), kind, heading, float(tlon), float(tlat), unsafe == 0,
                           int(len(zx)), unsafe, at_edge, longest, fallback))
    return result
