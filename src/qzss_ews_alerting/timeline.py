"""A sequence of alerts as a fire develops, checked against what it actually did.

At each step the planner sends a fresh alert from the latest fire perimeter and the
front's latest direction and speed. Ground that was under threat at the previous
step and is no longer (after a wind change, say) gets "All clear" ellipses. On a
receiver, an evacuation zone always overrides an all-clear, so an all-clear can
never tell someone in the new threat area they are safe.

When the fire's later perimeters are known (a reconstruction of a past fire), each
step is also scored: the share of the ground that actually burned within the
forecast horizon that the alert's zones covered.
"""

from __future__ import annotations

from dataclasses import dataclass

import shapely
from shapely.geometry.base import BaseGeometry

from . import camf
from .camf import quantise_local
from .ellipse import Ellipse, LocalEllipse
from .forecast import as_polygonal
from .frame import LocalFrame
from .planner import AlertPlan, camf_messages, cover, covered_fraction, plan_alert, reuse_plan
from .zones import ON_FOOT, Profile, Refuge


@dataclass
class TimelineStep:
    time: str
    plan: AlertPlan
    all_clear: list[Ellipse]
    covered_next: float | None  # share of the next horizon's actual burn inside the zones
    messages: list[dict]


ALL_CLEAR_MARGIN_M = 500.0


def all_clear_ellipses(previous_threat: BaseGeometry, plan: AlertPlan, min_area_m2: float = 250_000.0,
                       max_ellipses: int = 4, margin_m: float = ALL_CLEAR_MARGIN_M) -> list[Ellipse]:
    """Ellipses over ground that was under threat and no longer is.

    An all-clear over ground with fire in it, or fire heading into it, could cost
    lives. So an all-clear never touches a live evacuation zone, a fire ellipse,
    the current threat area or the fire, all widened by ``margin_m``. That is
    checked on the CAMF-rounded ellipses receivers will see, so safety never
    rests on a receiver letting a zone override an all-clear. Released ground
    that can't be covered that way gets no all-clear: over-warning is
    acceptable, and a false all-clear is not.
    """
    frame = LocalFrame.around(plan.fire)
    live = [frame.to_local(plan.threat), frame.to_local(plan.fire)]
    live += [z.ellipse.local_polygon(frame) for z in plan.zones]
    live += [e.local_polygon(frame) for e in plan.fire_ellipses]
    forbidden = shapely.union_all(live).buffer(margin_m)
    shapely.prepare(forbidden)
    released = as_polygonal(frame.to_local(previous_threat).difference(forbidden))
    if released.is_empty or released.area < min_area_m2:
        return []
    # Drop slivers: keep the parts that matter.
    parts = [g for g in getattr(released, "geoms", [released]) if g.area >= min_area_m2 / 4]
    if not parts:
        return []
    released = shapely.union_all(parts)
    # CAMF rounds axes up, by as much as 35%, so an ellipse fitted to the released
    # ground would spill back over the margin. An all-clear need not cover all of
    # that ground, so each ellipse is shrunk about its centre until its rounded
    # version stays clear. Ground left over simply gets no all-clear, and an
    # ellipse that can't be made clear is dropped, never sent.
    best: list[LocalEllipse] = []
    for count in range(1, max_ellipses + 1):
        safe = []
        for e in cover(released, count):
            for scale in (1.0, 0.85, 0.7, 0.55, 0.4):
                q = quantise_local(LocalEllipse(e.cx, e.cy, e.a * scale, e.b * scale, e.azimuth_deg), frame)
                if not forbidden.intersects(q.polygon()):
                    safe.append(q)
                    break
        if sum(q.area for q in safe) > sum(q.area for q in best):
            best = safe
    return [e.to_ellipse(frame) for e in best]


def all_clear_conflicts(plan: AlertPlan, all_clear: list[Ellipse], margin_m: float = 0.0) -> int:
    """How many all-clear ellipses touch a live zone, a fire ellipse, the threat
    area or the fire. Must be zero."""
    if not all_clear:
        return 0
    frame = LocalFrame.around(plan.fire)
    live = [frame.to_local(plan.threat), frame.to_local(plan.fire)]
    live += [z.ellipse.local_polygon(frame) for z in plan.zones]
    live += [e.local_polygon(frame) for e in plan.fire_ellipses]
    forbidden = shapely.union_all(live).buffer(margin_m) if margin_m else shapely.union_all(live)
    return sum(1 for e in all_clear if forbidden.intersects(e.local_polygon(frame)))


def plan_timeline(
    perimeters: list[tuple[str, BaseGeometry]],
    motion: dict[str, tuple[float, float]],
    horizon_steps: int = 3,
    horizon_min: float = 15.0,
    profile: Profile = ON_FOOT,
    max_zones: int = 5,
    refuges: list[Refuge] | None = None,
    provider: int = camf.PROVIDERS["NEMA"],
    onset_minute_of_week=None,
    progress=None,
    reuse: bool = False,
) -> list[TimelineStep]:
    """Plan an alert at each perimeter time that has a known motion.

    ``perimeters`` are (time, longitude/latitude polygon) pairs in order, evenly
    spaced so that ``horizon_steps`` steps make ``horizon_min`` minutes.
    ``motion`` maps a time to the front's (bearing in degrees, speed in km/h) up to
    then. ``onset_minute_of_week`` maps a time to its CAMF minute of the week.
    With ``reuse``, the previous alert is kept whenever it still does the job
    (``planner.reuse_plan``), so its messages need not be sent again.
    """
    steps: list[TimelineStep] = []
    previous_threat = None
    for i, (time, fire) in enumerate(perimeters):
        if time not in motion or fire.is_empty or fire.area == 0:
            continue
        bearing, speed = motion[time]
        plan = None
        if reuse and steps:
            plan = reuse_plan(steps[-1].plan, fire, bearing, speed, horizon_min, time=time)
        if plan is None:
            plan = plan_alert(fire, bearing, speed, horizon_min, max_zones=max_zones, profile=profile,
                              refuges=refuges, time=time)
        clear = all_clear_ellipses(previous_threat, plan) if previous_threat is not None else []
        if all_clear_conflicts(plan, clear):  # never send a false all-clear
            raise AssertionError(f"{time}: an all-clear touches live alert ground")
        covered = None
        if i + horizon_steps < len(perimeters):
            later = perimeters[i + horizon_steps][1]
            covered = covered_fraction(later.difference(fire), plan.ellipses)
        minute = onset_minute_of_week(time) if onset_minute_of_week else 0
        messages = camf_messages(plan, minute, provider, all_clear=clear)
        steps.append(TimelineStep(time, plan, clear, covered, messages))
        previous_threat = plan.threat
        if progress:
            progress(steps[-1])
    return steps
