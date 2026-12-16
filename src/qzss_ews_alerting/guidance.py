"""What a receiver does with an alert, on its own, with no network.

A receiver knows where it is from GNSS. It finds the zone it is in (of the zones
whose ellipse contains it, the one with the nearest centre) and follows that
zone's instruction:

- **escape:** go the zone's heading until clear of every zone ellipse, plus a
  safety distance. That point is the receiver's own waypoint.
- **refuge:** go to the refuge, unburnable ground to shelter in.

That needs no map and no connection. The sender's safety check
(``zones.choose_directions``) applies exactly this rule to every point of the
alert area before sending, so the directions a receiver shows were checked
against the fire's forecast movement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .ellipse import Ellipse, LocalEllipse, _inside
from .frame import LocalFrame
from .zones import Zone, _exit_distances


@dataclass(frozen=True)
class Guidance:
    in_zone: bool
    zone_index: int | None = None
    kind: str | None = None  # "escape" or "refuge"
    heading_deg: float | None = None  # the way to go, clockwise from true north
    distance_m: float | None = None  # to the waypoint
    waypoint_lon: float | None = None
    waypoint_lat: float | None = None
    in_fire: bool = False  # inside a fire ellipse


def evacuation_guidance(
    lon: float,
    lat: float,
    zones: list[Zone],
    fire: list[Ellipse] | None = None,
    safety_m: float = 300.0,
) -> Guidance:
    """Guidance for a receiver at (lon, lat)."""
    frame = LocalFrame(lon, lat)
    ox, oy = np.array([0.0]), np.array([0.0])
    in_fire = any(_inside(ox, oy, *frame.xy(e.lon, e.lat), e)[0] for e in (fire or []))
    local = []
    for z in zones:
        cx, cy = frame.xy(z.ellipse.lon, z.ellipse.lat)
        local.append(LocalEllipse(cx, cy, z.ellipse.semi_major_m, z.ellipse.semi_minor_m, z.ellipse.azimuth_deg))
    best, best_d = None, math.inf
    for i, e in enumerate(local):
        if _inside(ox, oy, e.cx, e.cy, Ellipse(0, 0, e.a, e.b, e.azimuth_deg))[0]:
            d = math.hypot(e.cx, e.cy)
            if d < best_d:
                best, best_d = i, d
    if best is None:
        return Guidance(in_zone=False, in_fire=in_fire)
    z = zones[best]
    if z.kind == "refuge":
        wx, wy = frame.xy(z.target_lon, z.target_lat)
        heading = math.degrees(math.atan2(wx, wy)) % 360.0
        distance = math.hypot(wx, wy)
    else:
        heading = z.heading_deg
        distance = float(_exit_distances(local, ox, oy, heading, safety_m, 50.0, 30_000.0)[0])
        wx, wy = distance * math.sin(math.radians(heading)), distance * math.cos(math.radians(heading))
    wlon, wlat = frame.lonlat(wx, wy)
    return Guidance(True, best, z.kind, heading, distance, float(wlon), float(wlat), in_fire)
