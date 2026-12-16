"""Plan the QZSS-EWS alerts that could have been sent for the 2026 Harcourt fire.

Reads a firesatellite.com incident bundle for the Harcourt fire of 9 January 2026,
in central Victoria. The bundle holds the burnt area reconstructed every 5 minutes
from Himawari-9 rapid scans (Source: Japan Meteorological Agency), VIIRS fire
pixels and the DataVic final perimeter (© State of Victoria, CC BY 4.0), plus the
front's speed and bearing for each interval. The reconstruction is not for
operational use, and neither is this.

For each 5-minute step it plans an alert from that step's perimeter and the front's
90th-percentile speed and bearing, then scores it against the perimeter 15 minutes
later. It writes one JSON file for the pitch web page.

Refuges are the officially designated Neighbourhood Safer Places - Bushfire Places
of Last Resort near the fire, from CFA's statewide list (``data/``). Harcourt itself
has none.

    uv run python examples/harcourt.py <bundle>/harcourt_2026 out.json [--profile on_foot|vehicle|fire_truck]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time as clock
from datetime import datetime, timezone
from pathlib import Path

from shapely.geometry import mapping, shape

from qzss_ews_alerting import FIRE_TRUCK, ON_FOOT, VEHICLE, Refuge
from qzss_ews_alerting.camf import PROVIDERS, secondary_ellipse
from qzss_ews_alerting.timeline import plan_timeline

PROFILES = {"on_foot": ON_FOOT, "vehicle": VEHICLE, "fire_truck": FIRE_TRUCK}
REFUGES = Path(__file__).parent / "data" / "nsp_bplr_near_harcourt.csv"


def load_refuges(path: Path) -> list[Refuge]:
    with open(path) as fh:
        rows = csv.DictReader(line for line in fh if not line.startswith("#"))
        return [Refuge(float(r["lon"]), float(r["lat"]), f"{r['name']}, {r['township']}") for r in rows]


def onset_minute(iso: str) -> int:
    """CAMF's minute of the week: weeks start Monday 00:00 UTC."""
    t = datetime.fromisoformat(iso).astimezone(timezone.utc)
    return t.weekday() * 1440 + t.hour * 60 + t.minute


def ring(geom, tolerance=0.0002):
    return mapping(geom.simplify(tolerance, preserve_topology=True))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", type=Path, help="the harcourt_2026 bundle folder")
    parser.add_argument("out", type=Path)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="on_foot")
    parser.add_argument("--max-zones", type=int, default=5)
    parser.add_argument("--start", default="14:30")
    parser.add_argument("--end", default="21:30")
    parser.add_argument("--refuges", type=Path, default=REFUGES, help="CSV of refuges; 'none' for no refuges")
    parser.add_argument("--reuse", action="store_true", help="keep the previous alert while it still does the job")
    args = parser.parse_args()

    features = json.loads((args.bundle / "map/vectors/perimeters.geojson").read_text())["features"]
    perimeters = [(f["properties"]["time"], shape(f["geometry"])) for f in features]
    with open(args.bundle / "fire_velocity/tables/front_speed_by_interval.csv") as fh:
        rows = {r["interval_end"]: r for r in csv.DictReader(fh)}
    motion = {}
    for iso, _ in perimeters:
        hhmm = iso[11:16]
        if args.start <= hhmm <= args.end and hhmm in rows:
            motion[iso] = (float(rows[hhmm]["bearing_deg"]), float(rows[hhmm]["p90_kmh"]))

    profile = PROFILES[args.profile]
    refuges = [] if str(args.refuges) == "none" else load_refuges(args.refuges)
    started = clock.time()

    def progress(step):
        p = step.plan
        print(f"{step.time[11:16]}  zones {len(p.zones)}  at risk {sum(z.unsafe_receivers for z in p.zones):3d}/"
              f"{sum(z.receivers_checked for z in p.zones):3d}  all-clear {len(step.all_clear)}  "
              f"covered next 15 min {'-' if step.covered_next is None else f'{step.covered_next:.3f}'}  "
              f"({clock.time() - started:.0f}s)", file=sys.stderr)

    steps = plan_timeline(perimeters, motion, horizon_steps=3, horizon_min=15.0, profile=profile,
                          max_zones=args.max_zones, refuges=refuges, provider=PROVIDERS["NEMA"],
                          onset_minute_of_week=onset_minute, progress=progress, reuse=args.reuse)

    by_time = dict(perimeters)
    out = {
        "incident": "harcourt_2026",
        "profile": profile.name,
        "evac_speed_kmh": profile.speed_kmh,
        "horizon_min": 15,
        "credits": [
            "Fire reconstruction: firesatellite.com (not for operational use)",
            "Himawari-9 rapid scan: Source: Japan Meteorological Agency",
            "Final perimeter: DataVic, © State of Victoria, CC BY 4.0",
            "Refuges: CFA, NSP-BPLR designated sites as at 02/12/2026; coordinates © OpenStreetMap contributors, ODbL",
        ],
        "refuges": [{"name": r.name, "lon": r.lon, "lat": r.lat} for r in refuges],
        "steps": [],
    }
    for s in steps:
        p = s.plan
        out["steps"].append({
            "time": s.time,
            "fire": ring(by_time[s.time]),
            "threat": ring(p.threat, 0.0005),
            "bearing_deg": p.bearing_deg,
            "speed_kmh": p.speed_kmh,
            "covered_next": s.covered_next,
            "over_warning": p.over_warning,
            "reused": bool(p.extra.get("reused")),
            "zones": [{
                "ellipse": z.ellipse.as_dict(),
                "polygon": mapping(z.ellipse.to_polygon(72)),
                "secondary": mapping(secondary_ellipse(z.ellipse, z.heading_deg).to_polygon(48)),
                "kind": z.kind,
                "heading_deg": z.heading_deg,
                "target": [z.target_lon, z.target_lat],
                "refuge": next((r.name for r in refuges if z.kind == "refuge"
                                and abs(r.lon - z.target_lon) < 1e-6 and abs(r.lat - z.target_lat) < 1e-6), None),
                "safe": z.safe,
                "receivers_checked": z.receivers_checked,
                "unsafe_receivers": z.unsafe_receivers,
                "at_fire_edge": z.at_fire_edge,
                "fallback": z.fallback,
            } for z in p.zones],
            "fire_ellipses": [{"ellipse": e.as_dict(), "polygon": mapping(e.to_polygon(72))} for e in p.fire_ellipses],
            "all_clear": [{"ellipse": e.as_dict(), "polygon": mapping(e.to_polygon(72))} for e in s.all_clear],
            "messages": [{"kind": m["kind"], "hex": m["hex"]} for m in s.messages],
        })
    out["perimeters"] = [{"time": t, "geometry": ring(g)} for t, g in perimeters if not g.is_empty]
    args.out.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {len(steps)} steps to {args.out} in {clock.time() - started:.0f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
