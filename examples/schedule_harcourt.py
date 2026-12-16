"""Run the Harcourt alerts through the scheduler, at several channel budgets.

Reads the JSON that examples/harcourt.py writes. Each 5-minute cycle's messages
go to an AlertScheduler with a budget of transmissions. It reports how many
transmissions each budget uses, how many it saves by not resending what is
still valid, and what it has to defer. A crew cut off just ahead of the front
is added at one cycle, to show it goes first.

    uv run python examples/schedule_harcourt.py harcourt_vehicle.json [--crew-at 17:45]
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

from shapely.geometry import shape

from qzss_ews_alerting.frame import LocalFrame
from qzss_ews_alerting.scheduler import AlertScheduler, candidates_from_messages, crew_in_danger


def bits_from_hex(h: str) -> str:
    return format(int(h, 16), "0124b")[:122]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("timeline", type=Path)
    parser.add_argument("--crew-at", default="17:45")
    args = parser.parse_args()
    steps = json.loads(args.timeline.read_text())["steps"]
    t0 = datetime.fromisoformat(steps[0]["time"])

    def run(budget):
        s = AlertScheduler(budget_per_cycle=budget)
        totals = {"wanted": 0, "sent": 0, "skipped": 0, "deferred_zones": 0, "deferred_other": 0, "crew": None}
        for step in steps:
            now = (datetime.fromisoformat(step["time"]) - t0).total_seconds() / 60
            messages = [{"kind": m["kind"], "bits": bits_from_hex(m["hex"])} for m in step["messages"]]
            cands = candidates_from_messages(messages, shape(step["fire"]), step["speed_kmh"],
                                             [z["receivers_checked"] for z in step["zones"]])
            if step["time"][11:16] == args.crew_at:
                z = step["zones"][0]["ellipse"]
                b = math.radians(step["bearing_deg"])
                lon, lat = LocalFrame(z["lon"], z["lat"]).lonlat(600 * math.sin(b), 600 * math.cos(b))
                cands.append(crew_in_danger(float(lon), float(lat), step["zones"][0]["heading_deg"], 4.0))
            r = s.cycle(now, cands)
            totals["wanted"] += 2 * len(cands)
            totals["sent"] += r.transmissions
            totals["skipped"] += len(r.still_valid)
            totals["deferred_zones"] += sum(1 for c in r.deferred if c.kind == "zone")
            totals["deferred_other"] += sum(1 for c in r.deferred if c.kind != "zone")
            for i, x in enumerate(r.sent):
                if x.candidate.kind == "crew":
                    totals["crew"] = f"sent {['first', 'second', 'third'][i] if i < 3 else i + 1} at {step['time'][11:16]}, {x.transmissions} times"
        return totals

    print(f"{len(steps)} cycles of 5 minutes. 'Wanted' resends every message twice, every cycle.")
    print(f"{'budget per cycle':>17} {'wanted':>7} {'sent':>6} {'saved':>6} {'still valid':>12} {'deferred zones':>15} {'deferred other':>15}  crew")
    for budget in (1000, 16, 10, 6, 4):
        t = run(budget)
        label = "unlimited" if budget == 1000 else str(budget)
        print(f"{label:>17} {t['wanted']:>7} {t['sent']:>6} {100 * (1 - t['sent'] / t['wanted']):>5.0f}% {t['skipped']:>12} "
              f"{t['deferred_zones']:>15} {t['deferred_other']:>15}  {t['crew']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
