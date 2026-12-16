"""Turn a fire front polygon and its forecast movement into QZSS-EWS alert ellipses.

QZSS-EWS can describe an alert area only as an ellipse. This library chooses the
ellipses for a moving fire: zones that follow the threat area, each with its own
evacuation waypoint, chosen and checked so nobody is sent into the fire's path.
"""

from .ellipse import Ellipse, fit_ellipse
from .frame import LocalFrame
from .guidance import Guidance, evacuation_guidance
from .planner import AlertPlan, covered_fraction, plan_alert, reuse_plan
from .scheduler import AlertScheduler, Candidate, Priority, crew_in_danger
from .zones import FIRE_TRUCK, ON_FOOT, VEHICLE, Profile, Refuge, Zone

__all__ = [
    "AlertScheduler",
    "Candidate",
    "Priority",
    "crew_in_danger",
    "reuse_plan",
    "FIRE_TRUCK",
    "ON_FOOT",
    "VEHICLE",
    "Profile",
    "AlertPlan",
    "Ellipse",
    "Guidance",
    "LocalFrame",
    "Refuge",
    "Zone",
    "covered_fraction",
    "evacuation_guidance",
    "fit_ellipse",
    "plan_alert",
]
