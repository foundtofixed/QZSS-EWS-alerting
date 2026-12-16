"""Tests for the alert planner: coverage, CAMF encoding, safety and guidance."""

import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Point, Polygon

from qzss_ews_alerting import FIRE_TRUCK, VEHICLE, LocalFrame, evacuation_guidance, fit_ellipse, plan_alert
from qzss_ews_alerting import camf
from qzss_ews_alerting.ellipse import minimum_enclosing_ellipse
from qzss_ews_alerting.forecast import swept_area
from qzss_ews_alerting.planner import camf_messages, covered_fraction
from qzss_ews_alerting.timeline import plan_timeline
from qzss_ews_alerting.zones import FireMotion

LON, LAT = 144.25, -36.99  # central Victoria


def local_polygon(coords):
    """A polygon given in metres around (LON, LAT), as longitude/latitude."""
    return LocalFrame(LON, LAT).to_lonlat(Polygon(coords))


def test_minimum_enclosing_ellipse_covers_every_point():
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(200, 2)) * [3000, 800]
    e = minimum_enclosing_ellipse(pts)
    theta = math.radians(e.azimuth_deg)
    u = (pts[:, 0] - e.cx) * math.sin(theta) + (pts[:, 1] - e.cy) * math.cos(theta)
    v = (pts[:, 0] - e.cx) * math.cos(theta) - (pts[:, 1] - e.cy) * math.sin(theta)
    assert ((u / e.a) ** 2 + (v / e.b) ** 2 <= 1 + 1e-9).all()
    assert e.a >= e.b
    # An east-west spread gives an east-west major axis.
    assert min(abs(e.azimuth_deg - 90), abs(e.azimuth_deg - 270)) < 5


def test_fit_ellipse_contains_the_polygon():
    poly = local_polygon([(0, 0), (4000, 500), (4500, 2000), (500, 1500)])
    e = fit_ellipse(poly)
    for x, y in poly.exterior.coords:
        assert e.contains(x, y) or e.to_polygon(360).buffer(1e-6).contains(Point(x, y))


def test_swept_area_moves_along_the_bearing():
    square = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
    east = swept_area(square, 90.0, 1000.0, half_angle_deg=0.0, simplify_m=0)
    minx, miny, maxx, maxy = east.bounds
    assert maxx == pytest.approx(1100, abs=1)
    assert (miny, maxy) == pytest.approx((0, 100), abs=1)
    assert east.area == pytest.approx(1100 * 100, rel=0.01)  # 1,100 m long, 100 m wide


def test_axis_table_matches_the_specification():
    published = {0: 0.216, 1: 0.292, 8: 2.418, 13: 10.933, 16: 27.035, 24: 302.322, 31: 2500.0}
    for code, km in published.items():
        assert camf.AXIS_M[code] / 1000 == pytest.approx(km, abs=0.0006)


def test_quantised_ellipse_still_covers_the_original():
    e = fit_ellipse(local_polygon([(0, 0), (3000, 400), (3300, 1800), (200, 1400)]))
    q = camf.quantise(e).ellipse
    frame = q.frame()
    original = e.local_polygon(frame, 180)
    assert q.local_polygon(frame, 360).buffer(1.0).contains(original)


def test_camf_round_trip():
    e = fit_ellipse(local_polygon([(0, 0), (2500, 0), (2500, 900), (0, 900)]))
    q = camf.quantise(e)
    heading = camf.sendable_headings(q.ellipse.azimuth_deg)[8]
    msg = camf.encode(q, camf.ALERT, camf.PROVIDERS["NSW RFS"], camf.FOREST_FIRE, camf.EXTREME, 4321,
                      heading_deg=heading)
    assert len(msg.bits) == 122 and len(msg.hex) == 31
    d = camf.decode(msg.bits)
    assert (d["message_type"], d["country"], d["provider"], d["hazard"]) == (1, 10, 9, 0b0011011)
    assert d["onset_time"] == 4322
    assert (d["list_a"], d["list_b"]) == (camf.IC_A_03, camf.IC_B_29)
    assert d["ellipse"] == q.ellipse
    assert d["heading_deg"] == pytest.approx(heading)


def test_camf_azimuth_is_measured_from_east():
    # A north-south major axis is 90 degrees from East in CAMF's convention.
    assert camf._azimuth_value(camf._azimuth_code(0.0)) == pytest.approx(0.0, abs=1.5)
    assert camf._azimuth_code(90.0) == 32  # an east-west axis: 0 degrees from East


@pytest.fixture(scope="module")
def eastward_fire():
    """A fire 3 km wide (north-south), moving east at 6 km/h."""
    fire = local_polygon([(-300, -1500), (300, -1500), (300, 1500), (-300, 1500)])
    return fire, 90.0, 6.0


def test_plan_covers_the_forecast_spread(eastward_fire):
    fire, bearing, speed = eastward_fire
    plan = plan_alert(fire, bearing, speed, 15, max_zones=4, profile=VEHICLE)
    # Where the fire really goes in 15 minutes (1.5 km east) is inside the zones.
    later = local_polygon([(-300, -1500), (1800, -1500), (1800, 1500), (-300, 1500)])
    assert covered_fraction(later.difference(fire), plan.ellipses) == pytest.approx(1.0, abs=1e-6)
    assert plan.messages == len(plan.zones) + len(plan.fire_ellipses)


def test_directions_never_run_ahead_of_or_back_into_the_fire(eastward_fire):
    fire, bearing, speed = eastward_fire
    plan = plan_alert(fire, bearing, speed, 15, max_zones=4, profile=VEHICLE)
    for z in plan.zones:
        off = abs((z.heading_deg - bearing + 180) % 360 - 180)
        assert 45 <= off <= 135
        assert z.heading_deg in [pytest.approx(h) for h in camf.sendable_headings(z.ellipse.azimuth_deg)]


def test_zones_across_the_front_get_different_directions(eastward_fire):
    fire, bearing, speed = eastward_fire
    plan = plan_alert(fire, bearing, speed, 15, max_zones=4, profile=VEHICLE)
    assert len(plan.zones) >= 2
    sides = {math.copysign(1, math.cos(math.radians(z.heading_deg))) for z in plan.zones}
    assert sides == {1.0, -1.0}  # some go north, some go south


def test_vehicles_get_clear_of_a_moderate_fire(eastward_fire):
    fire, bearing, speed = eastward_fire
    plan = plan_alert(fire, bearing, speed, 15, max_zones=5, profile=VEHICLE)
    assert plan.safe


def test_fire_trucks_get_the_burnover_fallback_only_when_needed(eastward_fire):
    fire, bearing, _ = eastward_fire
    fast = plan_alert(fire, bearing, 12.0, 15, max_zones=2, profile=FIRE_TRUCK)
    for z in fast.zones:
        assert (z.fallback == "burnover protocol") == bool(z.unsafe_receivers or z.at_fire_edge)


def test_burnt_ground_is_not_dangerous(eastward_fire):
    fire, bearing, speed = eastward_fire
    frame = LocalFrame.around(fire)
    motion = FireMotion(frame.to_local(fire), bearing, speed, 20.0, 100.0)
    cx, cy = frame.xy(fire.centroid.x, fire.centroid.y)
    ahead_x = cx + 1000.0
    assert not motion.dangerous(np.array([cx]), np.array([cy]), np.array([5.0]))[0]
    assert motion.dangerous(np.array([ahead_x]), np.array([cy]), np.array([12.0]))[0]


def test_receiver_follows_its_zone(eastward_fire):
    fire, bearing, speed = eastward_fire
    plan = plan_alert(fire, bearing, speed, 15, max_zones=4, profile=VEHICLE)
    z = plan.zones[0]
    g = evacuation_guidance(z.ellipse.lon, z.ellipse.lat, plan.zones, plan.fire_ellipses)
    assert g.in_zone and g.heading_deg == pytest.approx(z.heading_deg)
    far = evacuation_guidance(LON + 1.0, LAT, plan.zones, plan.fire_ellipses)
    assert not far.in_zone


def test_wind_change_sends_all_clear():
    fire = local_polygon([(-500, -500), (500, -500), (500, 500), (-500, 500)])
    perimeters = [("t0", fire), ("t1", fire)]
    motion = {"t0": (90.0, 20.0), "t1": (0.0, 8.0)}  # a 5 km run east, then the wind turns north
    steps = plan_timeline(perimeters, motion, horizon_steps=1, profile=VEHICLE, max_zones=2)
    assert steps[0].all_clear == []
    assert steps[1].all_clear, "ground far east of the fire is no longer threatened"
    clear = shapely.union_all([e.to_polygon() for e in steps[1].all_clear])
    far_east = LocalFrame(LON, LAT).lonlat(4500.0, 0.0)
    assert clear.contains(Point(*far_east))
    from qzss_ews_alerting.timeline import all_clear_conflicts
    assert all_clear_conflicts(steps[1].plan, steps[1].all_clear) == 0
    kinds = [m["kind"] for m in steps[1].messages]
    assert kinds.count("all clear") == len(steps[1].all_clear)
    assert all(camf.decode(m["bits"])["message_type"] == camf.ALL_CLEAR
               for m in steps[1].messages if m["kind"] == "all clear")


def test_camf_messages_have_distinct_keys(eastward_fire):
    fire, bearing, speed = eastward_fire
    plan = plan_alert(fire, bearing, speed, 15, max_zones=4, profile=VEHICLE)
    msgs = camf_messages(plan, 100)
    onsets = [camf.decode(m["bits"])["onset_time"] for m in msgs]
    assert len(set(onsets)) == len(onsets)


def test_an_all_clear_never_touches_a_live_zone_the_threat_or_the_fire():
    from qzss_ews_alerting.timeline import all_clear_conflicts

    fire = local_polygon([(-800, -800), (800, -800), (800, 800), (-800, 800)])
    # The fire runs east, then the wind swings through north to west.
    for second in (0.0, 45.0, 315.0, 270.0, 180.0):
        perimeters = [("t0", fire), ("t1", fire)]
        motion = {"t0": (90.0, 10.0), "t1": (second, 10.0)}
        steps = plan_timeline(perimeters, motion, horizon_steps=1, profile=VEHICLE, max_zones=3)
        last = steps[-1]
        assert all_clear_conflicts(last.plan, last.all_clear) == 0
        # Not even within the safety margin.
        assert all_clear_conflicts(last.plan, last.all_clear, margin_m=450.0) == 0
