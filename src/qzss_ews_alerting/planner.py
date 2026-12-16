"""Plan the ellipses an alert sends.

Each QZSS-EWS message carries one ellipse. A single ellipse around a long, bent fire
front warns a lot of people who are not in danger. More ellipses (more messages)
follow the front more closely. ``cover`` splits the threat area greedily, where a
split saves the most ellipse area, until it reaches the message budget or a split
stops paying for itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import shapely
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from . import camf
from .camf import quantise_local
from .ellipse import Ellipse, LocalEllipse, fit_local
from .forecast import as_polygonal, threat_area
from .frame import LocalFrame
from .zones import ON_FOOT, FireMotion, Profile, Refuge, Zone, choose_directions

_FAR = 1.0e6  # metres: far enough to make a half-plane out of a rectangle


def _half_planes(point, direction):
    """The two half-planes either side of the line through ``point`` along ``direction``."""
    px, py = point
    dx, dy = direction
    nx, ny = dy, -dx  # normal to the line
    a = Polygon([
        (px - dx * _FAR, py - dy * _FAR),
        (px + dx * _FAR, py + dy * _FAR),
        (px + dx * _FAR + nx * _FAR, py + dy * _FAR + ny * _FAR),
        (px - dx * _FAR + nx * _FAR, py - dy * _FAR + ny * _FAR),
    ])
    b = Polygon([
        (px - dx * _FAR, py - dy * _FAR),
        (px + dx * _FAR, py + dy * _FAR),
        (px + dx * _FAR - nx * _FAR, py + dy * _FAR - ny * _FAR),
        (px - dx * _FAR - nx * _FAR, py - dy * _FAR - ny * _FAR),
    ])
    return a, b


def _candidate_splits(piece: BaseGeometry, e: LocalEllipse):
    theta = math.radians(e.azimuth_deg)
    major = (math.sin(theta), math.cos(theta))
    minor = (math.cos(theta), -math.sin(theta))
    cuts = [((e.cx + s * e.a * major[0], e.cy + s * e.a * major[1]), minor) for s in (-0.5, -0.25, 0.0, 0.25, 0.5)]
    cuts.append(((e.cx, e.cy), major))
    for point, direction in cuts:
        a, b = _half_planes(point, direction)
        left = as_polygonal(piece.intersection(a))
        right = as_polygonal(piece.intersection(b))
        if left.is_empty or right.is_empty:
            continue
        if min(left.area, right.area) < 0.02 * piece.area:
            continue
        yield left, right


def cover(region: BaseGeometry, max_ellipses: int = 1, min_gain: float = 0.05) -> list[LocalEllipse]:
    """Cover a region in a metric frame with at most ``max_ellipses`` ellipses.

    Every point of the region is inside at least one ellipse. A split is kept only
    if it cuts the total ellipse area by at least ``min_gain`` of the current total.
    """
    pieces = [region]
    fits = [fit_local(region)]
    while len(fits) < max_ellipses:
        total = sum(f.area for f in fits)
        best = None
        for i, (piece, current) in enumerate(zip(pieces, fits)):
            for left, right in _candidate_splits(piece, current):
                fl, fr = fit_local(left), fit_local(right)
                gain = current.area - fl.area - fr.area
                if best is None or gain > best[0]:
                    best = (gain, i, left, right, fl, fr)
        if best is None or best[0] < min_gain * total:
            break
        _, i, left, right, fl, fr = best
        pieces[i:i + 1] = [left, right]
        fits[i:i + 1] = [fl, fr]
    return fits


def lateral_zones(region: BaseGeometry, bearing_deg: float, count: int) -> list[LocalEllipse]:
    """Split a region into ``count`` strips running along the fire's direction of
    travel, side by side across the front, and fit an ellipse to each.

    People in different strips sit at different places along the fire front, so
    each strip can get its own way out.
    """
    theta = math.radians(bearing_deg)
    forward = (math.sin(theta), math.cos(theta))
    across = (math.cos(theta), -math.sin(theta))  # to the right of the direction of travel
    coords = shapely.get_coordinates(region)
    offsets = coords[:, 0] * across[0] + coords[:, 1] * across[1]
    edges = [offsets.min() + (offsets.max() - offsets.min()) * i / count for i in range(count + 1)]
    zones = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        strip = Polygon([
            (across[0] * lo - forward[0] * _FAR, across[1] * lo - forward[1] * _FAR),
            (across[0] * hi - forward[0] * _FAR, across[1] * hi - forward[1] * _FAR),
            (across[0] * hi + forward[0] * _FAR, across[1] * hi + forward[1] * _FAR),
            (across[0] * lo + forward[0] * _FAR, across[1] * lo + forward[1] * _FAR),
        ])
        piece = as_polygonal(region.intersection(strip))
        if not piece.is_empty and piece.area > 0.01 * region.area:
            zones.append(fit_local(piece))
    return zones


@dataclass
class AlertPlan:
    """The messages one alert sends, and how well they fit the threat.

    ``zones`` cover the threat area: the fire, where it may spread within
    ``horizon_min``, and a margin. Each zone is one message: an ellipse and the
    waypoint for everyone inside it. ``fire_ellipses`` cover the fire's current
    extent, so receivers can show where it is.
    """

    zones: list[Zone]
    fire_ellipses: list[Ellipse]
    fire: BaseGeometry  # longitude/latitude
    threat: BaseGeometry  # longitude/latitude
    bearing_deg: float
    speed_kmh: float
    horizon_min: float
    threat_area_m2: float
    alert_area_m2: float  # the union of the zone ellipses
    time: str | None = None
    profile: Profile = ON_FOOT
    extra: dict = field(default_factory=dict)

    @property
    def ellipses(self) -> list[Ellipse]:
        return [z.ellipse for z in self.zones]

    @property
    def messages(self) -> int:
        return len(self.zones) + len(self.fire_ellipses)

    @property
    def safe(self) -> bool:
        """Whether every zone's waypoint was checked safe against the fire's movement."""
        return all(z.safe for z in self.zones)

    @property
    def over_warning(self) -> float:
        """Alert area over threat area: 1.0 would be a perfect fit."""
        return self.alert_area_m2 / self.threat_area_m2 if self.threat_area_m2 else math.inf


def plan_alert(
    fire: BaseGeometry,
    bearing_deg: float,
    speed_kmh: float,
    horizon_min: float = 15.0,
    max_zones: int = 4,
    max_fire_ellipses: int = 1,
    half_angle_deg: float = 20.0,
    margin_m: float = 200.0,
    fire_margin_m: float = 100.0,
    profile: Profile = ON_FOOT,
    refuges: list[Refuge] | None = None,
    time: str | None = None,
) -> AlertPlan:
    """Plan an alert for a fire (a longitude/latitude polygon) moving along a bearing.

    ``speed_kmh`` should be a high estimate of the front's speed (the 90th
    percentile, say): the safety check is only as good as the forecast.
    """
    frame = LocalFrame.around(fire)
    fire_local = frame.to_local(fire)
    motion = FireMotion(fire_local, bearing_deg, speed_kmh, half_angle_deg, fire_margin_m)
    # Burnt ground cannot burn again: the threat is the fire's edge and where it may spread.
    threat = threat_area(fire_local, bearing_deg, speed_kmh, horizon_min, half_angle_deg, margin_m)
    threat = as_polygonal(threat.difference(motion.burnt_safe))
    local_fire = [quantise_local(e, frame) for e in cover(fire_local.buffer(fire_margin_m), max_fire_ellipses)]
    # Add zones across the front until everyone has a safe way out, or the message
    # budget runs out. Fewer messages win a tie.
    best = None
    for count in range(1, max_zones + 1):
        # Receivers see the CAMF-rounded ellipses, so everything is checked on those.
        local_zones = [quantise_local(z, frame) for z in lateral_zones(threat, bearing_deg, count)]
        zones = choose_directions(local_zones, motion, bearing_deg, frame, profile.speed_kmh,
                                  refuges=refuges, shelter_in_vehicle=profile.shelter_in_vehicle)
        checked = sum(z.receivers_checked for z in zones)
        at_risk = sum(z.unsafe_receivers for z in zones) / checked if checked else 0.0
        if best is None or at_risk < best[0] - 1e-9:
            best = (at_risk, local_zones, zones)
        if at_risk == 0:
            break
    _, local_zones, zones = best
    alert_area = shapely.union_all([e.polygon() for e in local_zones]).area
    return AlertPlan(
        zones=zones,
        fire_ellipses=[e.to_ellipse(frame) for e in local_fire],
        fire=fire,
        threat=frame.to_lonlat(threat),
        bearing_deg=bearing_deg,
        speed_kmh=speed_kmh,
        horizon_min=horizon_min,
        threat_area_m2=threat.area,
        alert_area_m2=alert_area,
        time=time,
        profile=profile,
    )


def covered_fraction(area: BaseGeometry, ellipses: list[Ellipse]) -> float:
    """The fraction of a longitude/latitude area that lies inside the ellipses."""
    if area.is_empty:
        return 1.0
    frame = LocalFrame.around(area)
    local = frame.to_local(area)
    if local.area <= 0:
        return 1.0
    alert = shapely.union_all([e.local_polygon(frame) for e in ellipses])
    return local.intersection(alert).area / local.area


def camf_messages(
    plan: AlertPlan,
    onset_minute_of_week: int = 0,
    provider: int = camf.PROVIDERS["NEMA"],
    hazard: int = camf.FOREST_FIRE,
    all_clear: list[Ellipse] | None = None,
) -> list[dict]:
    """The CAMF messages for a plan, in sending order: one per zone (main ellipse
    plus the evacuation area as a B3 secondary ellipse), one per fire ellipse, then
    any all-clear ellipses. Each gets its own onset minute, so their alert keys
    differ."""
    out = []
    minute = onset_minute_of_week
    for z in plan.zones:
        msg = camf.encode(camf.quantise(z.ellipse), camf.ALERT, provider, hazard, camf.EXTREME, minute,
                          instructions=(camf.IC_A_03, camf.IC_B_29), heading_deg=z.heading_deg)
        out.append({"kind": "zone", "hex": msg.hex, "bits": msg.bits})
        minute += 1
    for e in plan.fire_ellipses:
        msg = camf.encode(camf.quantise(e), camf.ALERT, provider, hazard, camf.EXTREME, minute,
                          instructions=(camf.IC_A_28, camf.IC_B_07))
        out.append({"kind": "fire", "hex": msg.hex, "bits": msg.bits})
        minute += 1
    for e in all_clear or []:
        msg = camf.encode(camf.quantise(e), camf.ALL_CLEAR, provider, hazard, camf.UNKNOWN, minute,
                          instructions=(camf.IC_A_32, camf.IC_B_07))
        out.append({"kind": "all clear", "hex": msg.hex, "bits": msg.bits})
        minute += 1
    return out


def reuse_plan(
    previous: AlertPlan,
    fire: BaseGeometry,
    bearing_deg: float,
    speed_kmh: float,
    horizon_min: float = 15.0,
    half_angle_deg: float = 20.0,
    margin_m: float = 200.0,
    fire_margin_m: float = 100.0,
    time: str | None = None,
    min_coverage: float = 0.999,
) -> AlertPlan | None:
    """The previous alert, if it still does the job; otherwise None.

    Receivers keep an alert until it expires or is replaced, so an alert that
    still holds needs no new messages, which leaves the channel for something
    else. It holds when its zones still cover the new threat area, its fire
    ellipses still cover the fire, and every checked receiver following its
    directions still gets clear under the new forecast. Zones sending people to a
    refuge are always replanned.
    """
    from dataclasses import replace

    import numpy as np

    from .zones import _check_heading, _sample, assign_zone

    if not previous.zones or any(z.kind != "escape" for z in previous.zones):
        return None
    profile = previous.profile
    frame = LocalFrame.around(fire)
    fire_local = frame.to_local(fire)
    motion = FireMotion(fire_local, bearing_deg, speed_kmh, half_angle_deg, fire_margin_m)
    threat = threat_area(fire_local, bearing_deg, speed_kmh, horizon_min, half_angle_deg, margin_m)
    threat = as_polygonal(threat.difference(motion.burnt_safe))
    zones = [LocalEllipse(*frame.xy(z.ellipse.lon, z.ellipse.lat), z.ellipse.semi_major_m, z.ellipse.semi_minor_m,
                          z.ellipse.azimuth_deg) for z in previous.zones]
    union = shapely.union_all([z.polygon() for z in zones])
    if threat.area and threat.intersection(union).area / threat.area < min_coverage:
        return None
    fires = shapely.union_all([e.local_polygon(frame) for e in previous.fire_ellipses])
    if fire_local.buffer(fire_margin_m).difference(fires).area > 0.001 * fire_local.area:
        return None
    xs, ys = zip(*(_sample(z) for z in zones))
    px, py = np.concatenate(xs), np.concatenate(ys)
    keep = ~shapely.contains_xy(motion.burnt_safe, px, py)
    px, py = px[keep], py[keep]
    owner = assign_zone(px, py, zones)
    edge = motion.dangerous(px, py, np.zeros_like(px))
    updated = []
    for i, z in enumerate(previous.zones):
        mine = (owner == i) & ~edge
        ok, trip = _check_heading(zones, motion, px[mine], py[mine], z.heading_deg, profile.speed_kmh, 300.0)
        if not ok.all():
            return None
        at_edge = int(((owner == i) & edge).sum())
        updated.append(replace(z, safe=True, receivers_checked=int(mine.sum()), unsafe_receivers=0, at_fire_edge=at_edge,
                               longest_trip_min=float(trip.max()) if len(trip) else 0.0,
                               fallback="burnover protocol" if at_edge and profile.shelter_in_vehicle else None))
    return AlertPlan(
        zones=updated,
        fire_ellipses=previous.fire_ellipses,
        fire=fire,
        threat=frame.to_lonlat(threat),
        bearing_deg=bearing_deg,
        speed_kmh=speed_kmh,
        horizon_min=horizon_min,
        threat_area_m2=threat.area,
        alert_area_m2=union.area,
        time=time,
        profile=profile,
        extra={"reused": True},
    )
