"""Tests for the alert scheduler: validity, priority and the transmission budget."""

import pytest

from qzss_ews_alerting import LocalFrame, camf
from qzss_ews_alerting.ellipse import Ellipse
from qzss_ews_alerting.scheduler import AlertScheduler, Candidate, Priority, crew_in_danger

LON, LAT = 144.25, -36.99


def zone(dx=0.0, a=3000.0, b=1500.0, az=90.0, heading=None, minutes=10.0, people=40, onset=0):
    lon, lat = LocalFrame(LON, LAT).lonlat(dx, 0.0)
    q = camf.quantise(Ellipse(float(lon), float(lat), a, b, az))
    h = camf.sendable_headings(q.ellipse.azimuth_deg)[8] if heading is None else heading
    msg = camf.encode(q, camf.ALERT, onset_minute_of_week=onset, heading_deg=h)
    return Candidate("zone", msg.bits, q.ellipse, h, minutes, people)


def info(kind):
    q = camf.quantise(Ellipse(LON, LAT, 2000.0, 1000.0, 45.0))
    t = camf.ALL_CLEAR if kind == "all clear" else camf.ALERT
    return Candidate(kind, camf.encode(q, t).bits, q.ellipse)


def test_unchanged_message_is_not_resent_until_refresh():
    s = AlertScheduler(budget_per_cycle=20, refresh_after_min=30)
    z = zone()
    assert [x.reason for x in s.cycle(0, [z]).sent] == ["new"]
    later = zone(onset=5)  # same content, sent at a later minute
    r = s.cycle(5, [later])
    assert r.sent == [] and len(r.still_valid) == 1
    r = s.cycle(35, [later])
    assert [(x.reason, x.candidate.priority) for x in r.sent] == [("refresh", Priority.REFRESH)]


def test_zone_inside_a_valid_zone_with_the_same_direction_is_skipped():
    s = AlertScheduler(budget_per_cycle=20)
    big = zone(a=5000, b=3000)
    s.cycle(0, [big])
    small = zone(a=1500, b=800, heading=big.heading_deg)
    assert s.cycle(5, [big, small]).still_valid == [big, small]
    turned = zone(a=1500, b=800, heading=(big.heading_deg + 90) % 360)
    assert [x.candidate for x in s.cycle(10, [big, turned]).sent] == [turned]


def test_crew_in_danger_goes_first_and_is_repeated_more():
    s = AlertScheduler(budget_per_cycle=6, repeats=2, crew_repeats=3)  # crew 3 + zone 2, nothing else fits
    crew = crew_in_danger(LON + 0.01, LAT, 180.0, minutes_to_fire=4)
    r = s.cycle(0, [info("all clear"), zone(minutes=12), info("fire"), crew])
    assert r.sent[0].candidate.kind == "crew" and r.sent[0].transmissions == 3
    assert [x.candidate.kind for x in r.sent] == ["crew", "zone"]
    assert [c.kind for c in r.deferred] == ["fire", "all clear"]
    assert r.transmissions == 5


def test_sooner_zones_go_before_later_ones():
    s = AlertScheduler(budget_per_cycle=2)
    late, soon = zone(dx=0, minutes=40), zone(dx=9000, minutes=5)
    r = s.cycle(0, [late, soon])
    assert [x.candidate for x in r.sent] == [soon] and r.deferred == [late]
    assert soon.priority == Priority.EVACUATE_NOW and late.priority == Priority.EVACUATE


def test_crew_message_is_the_smallest_camf_ellipse():
    crew = crew_in_danger(LON, LAT, 200.0, 3)
    assert crew.ellipse.semi_major_m == pytest.approx(camf.AXIS_M[0])
    assert camf.decode(crew.bits)["severity"] == camf.EXTREME


def test_a_still_valid_alert_is_reused_and_a_turned_fire_is_replanned():
    from shapely.geometry import Polygon

    from qzss_ews_alerting import VEHICLE, plan_alert
    from qzss_ews_alerting.planner import reuse_plan

    frame = LocalFrame(LON, LAT)
    fire = frame.to_lonlat(Polygon([(-300, -1500), (300, -1500), (300, 1500), (-300, 1500)]))
    first = plan_alert(fire, 90.0, 6.0, 15, max_zones=4, profile=VEHICLE)
    assert first.safe
    # Five minutes on, the fire has hardly moved: the alert still holds.
    later = frame.to_lonlat(Polygon([(-300, -1500), (350, -1500), (350, 1500), (-300, 1500)]))
    same = reuse_plan(first, later, 90.0, 6.0)
    assert same is not None and same.extra["reused"]
    assert [z.heading_deg for z in same.zones] == [z.heading_deg for z in first.zones]
    # The wind turns north: the old zones no longer cover the threat.
    assert reuse_plan(first, later, 0.0, 6.0) is None
