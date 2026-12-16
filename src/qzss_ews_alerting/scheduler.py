"""Decide which alert messages go out, in what order, and how often.

QZSS-EWS has very little capacity. DCX alerts go out about every 2-4 seconds, so
one message ties up the alert capacity of the whole footprint for a few seconds.
Worse, messages from outside Japan get no priority on the satellite side: "The
transmission order of DCX messages is determined by the order in which they are
received from outside Japan, with each message being transmitted as many times
as received" (IS-QZSS-DCX-004, §4.1.4). So the sender must prioritise before
submitting, and must not flood the queue with messages that could delay an
urgent one.

``AlertScheduler`` runs once per planning cycle with a budget of transmissions
(this provider's share of the channel for the cycle). It:

1. **Skips what is still valid.** Receivers keep an alert until it expires or is
   replaced. A message whose content is already out there, or a zone already
   inside a valid zone that gives the same direction, is not sent again until
   it is due a refresh for receivers that weren't listening.
2. **Ranks the rest:** a crew in imminent danger first, then evacuation zones
   by how soon the fire reaches them, then the fire's extent, then all-clears,
   then refreshes.
3. **Fills the budget in that order.** Each message costs its repeats (crews in
   danger are repeated more). What doesn't fit is deferred, and reported with
   who that leaves waiting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from . import camf
from .ellipse import Ellipse, _inside
from .frame import LocalFrame


class Priority(IntEnum):
    CREW_IN_DANGER = 0  # a crew the fire will reach that can't be contacted any other way
    EVACUATE_NOW = 1  # an evacuation zone the fire reaches within the horizon
    EVACUATE = 2  # an evacuation zone with more time
    FIRE_EXTENT = 3  # where the fire is now
    ALL_CLEAR = 4
    REFRESH = 5  # a still-valid message, resent for receivers that weren't listening


@dataclass
class Candidate:
    """A message the planner would like sent this cycle."""

    kind: str  # "crew", "zone", "fire" or "all clear"
    bits: str  # the 122-bit CAMF message
    ellipse: Ellipse
    heading_deg: float | None = None  # for zones and crews: the way out
    minutes_to_fire: float = math.inf  # how soon the fire reaches it
    people: int = 0  # simulated receivers it guides (a proxy for people)
    priority: Priority | None = None

    def __post_init__(self):
        if self.priority is None:
            self.priority = {
                "crew": Priority.CREW_IN_DANGER,
                "fire": Priority.FIRE_EXTENT,
                "all clear": Priority.ALL_CLEAR,
            }.get(self.kind, Priority.EVACUATE_NOW if self.minutes_to_fire <= 15 else Priority.EVACUATE)

    @property
    def content(self) -> str:
        """The message without its type and onset time: the same content sent as an
        Update, or at a later minute, says the same thing."""
        return self.bits[2:25] + self.bits[40:]


@dataclass
class Sent:
    candidate: Candidate
    transmissions: int
    reason: str  # "new", "changed" or "refresh"


@dataclass
class CycleReport:
    sent: list[Sent] = field(default_factory=list)
    deferred: list[Candidate] = field(default_factory=list)
    still_valid: list[Candidate] = field(default_factory=list)  # skipped: already out there

    @property
    def transmissions(self) -> int:
        return sum(s.transmissions for s in self.sent)


@dataclass
class _Active:
    candidate: Candidate
    sent_at: float


def _covered_by(c: Candidate, active: list[_Active], tolerance_deg: float = 11.25) -> bool:
    """Whether a zone lies inside a still-valid zone that gives the same direction."""
    if c.kind != "zone":
        return False
    e = c.ellipse
    frame = LocalFrame(e.lon, e.lat)
    t = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    theta = math.radians(e.azimuth_deg)
    major = np.array([math.sin(theta), math.cos(theta)])
    minor = np.array([math.cos(theta), -math.sin(theta)])
    pts = np.outer(e.semi_major_m * np.cos(t), major) + np.outer(e.semi_minor_m * np.sin(t), minor)
    for a in active:
        o = a.candidate
        if o.kind != "zone" or o.heading_deg is None or c.heading_deg is None:
            continue
        if abs((o.heading_deg - c.heading_deg + 180) % 360 - 180) > tolerance_deg / 2:
            continue
        cx, cy = frame.xy(o.ellipse.lon, o.ellipse.lat)
        if _inside(pts[:, 0], pts[:, 1], cx, cy, o.ellipse).all():
            return True
    return False


class AlertScheduler:
    """Chooses each cycle's messages within a transmission budget, remembering what
    is still valid on receivers."""

    def __init__(self, budget_per_cycle: int, refresh_after_min: float = 30.0,
                 repeats: int = 2, crew_repeats: int = 3, valid_for_min: float = 360.0) -> None:
        self.budget = budget_per_cycle
        self.refresh_after = refresh_after_min
        self.repeats = repeats
        self.crew_repeats = crew_repeats
        self.valid_for = valid_for_min  # CAMF duration code 01: under 6 hours
        self.active: list[_Active] = []

    def cycle(self, now_min: float, candidates: list[Candidate]) -> CycleReport:
        report = CycleReport()
        # What the planner no longer wants has been superseded (its area gets an all-clear
        # from the planner); expired messages drop out too.
        wanted = {c.content for c in candidates}
        self.active = [a for a in self.active
                       if a.candidate.content in wanted and now_min - a.sent_at < self.valid_for]
        by_content = {a.candidate.content: a for a in self.active}

        queue: list[tuple[Candidate, str]] = []
        for c in candidates:
            prior = by_content.get(c.content)
            if prior is not None or _covered_by(c, self.active):
                if prior is not None and now_min - prior.sent_at >= self.refresh_after:
                    queue.append((Candidate(c.kind, c.bits, c.ellipse, c.heading_deg, c.minutes_to_fire,
                                            c.people, Priority.REFRESH), "refresh"))
                else:
                    report.still_valid.append(c)
                continue
            queue.append((c, "changed" if c.kind == "zone" and self.active else "new"))

        queue.sort(key=lambda q: (q[0].priority, q[0].minutes_to_fire, -q[0].people))
        left = self.budget
        for c, reason in queue:
            cost = self.crew_repeats if c.priority == Priority.CREW_IN_DANGER else self.repeats
            if cost <= left:
                report.sent.append(Sent(c, cost, reason))
                left -= cost
                prior = by_content.get(c.content)
                if prior is not None:
                    prior.sent_at = now_min
                else:
                    self.active.append(_Active(c, now_min))
            else:
                report.deferred.append(c)
        return report


def crew_in_danger(lon: float, lat: float, heading_deg: float, minutes_to_fire: float,
                   onset_minute_of_week: int = 0, provider: int = camf.PROVIDERS["NEMA"]) -> Candidate:
    """A message for one crew that can't be contacted any other way: the smallest
    ellipse CAMF can send around it (about 216 m), with its way out as the
    secondary ellipse. Every receiver in the footprint gets it, so it is not
    private, and it costs the same air time as an alert for a whole town."""
    q = camf.quantise(Ellipse(lon, lat, 1.0, 1.0, 0.0))
    headings = camf.sendable_headings(q.ellipse.azimuth_deg)
    heading = min(headings, key=lambda h: abs((h - heading_deg + 180) % 360 - 180))
    msg = camf.encode(q, camf.ALERT, provider, camf.FOREST_FIRE, camf.EXTREME, onset_minute_of_week,
                      instructions=(camf.IC_A_03, camf.IC_B_29), heading_deg=heading)
    return Candidate("crew", msg.bits, q.ellipse, heading, minutes_to_fire, 1)


def candidates_from_messages(messages: list[dict], fire, speed_kmh: float, people: list[int] | None = None) -> list[Candidate]:
    """Scheduler candidates from a plan's CAMF messages (``planner.camf_messages``).

    Each message's ellipse and direction are read back from its bits, so the
    scheduler works on exactly what receivers get. ``minutes_to_fire`` is the
    distance from the fire (a longitude/latitude polygon) to a zone's centre at
    ``speed_kmh``. ``people`` gives each zone's checked receivers, in order.
    """
    from shapely.geometry import Point

    frame = LocalFrame.around(fire)
    fire_local = frame.to_local(fire)
    metres_per_min = max(speed_kmh, 0.1) * 1000.0 / 60.0
    out, zone = [], 0
    for m in messages:
        d = camf.decode(m["bits"])
        e = d["ellipse"]
        if m["kind"] == "zone":
            dist = fire_local.distance(Point(*frame.xy(e.lon, e.lat)))
            n = people[zone] if people else 0
            out.append(Candidate("zone", m["bits"], e, d.get("heading_deg"), dist / metres_per_min, n))
            zone += 1
        else:
            out.append(Candidate(m["kind"], m["bits"], e))
    return out
