# QZSS-EWS-alerting

Turn a moving bushfire front into satellite emergency alerts that tell each stretch
of the front which way to go, checked against the fire's forecast spread, with no
mobile network needed.

Japan's QZSS (Michibiki) and Europe's Galileo broadcast emergency alerts in the
same 122-bit format, CAMF. A CAMF alert can describe its area only as an
**ellipse**. That suits an earthquake. A bushfire front is long, bent and moving,
and people at different places along it need different directions: running ahead
of a fire or back towards it is how people die.

This library takes the fire front polygon and its forecast direction and speed,
and plans the alert:

- **Zones across the front.** The threat area (the fire's active edge, where it
  may spread within the forecast horizon, and a margin) is split into zones side
  by side along the front. Each zone is one CAMF alert.
- **A direction for each zone.** Each zone's alert carries an evacuation
  direction as CAMF's secondary ellipse: the evacuation area, with instruction
  IC-A-03 ("leave the area immediately and reach the evacuation point indicated
  by the area plotted in yellow"). Directions are always to the side of the
  fire's path, never ahead of it or back towards it.
- **Checked before sending.** The sender simulates a receiver at every point of
  each zone following its zone's direction at the receiver profile's speed. It
  checks that none is in the fire's forecast path at any moment of the trip. The
  planner adds zones until everyone has a safe way out, or reports how many are
  at risk.
- **Burnt ground can't burn again.** The danger is the fire's active edge and
  where it may spread, not the ground already burnt.
- **Refuges as a last resort.** Where some people can't get away in time,
  unburnable ground, such as a large asphalt car park, can be the instruction
  instead.
- **Profiles.** On foot, civilian vehicle, and fire truck with crew protection.
  These differ in speed and in fallback: a protected fire truck that can't get
  clear falls back on its burnover protocol.
- **All clear on a wind change, never on live ground.** Ground that was under
  threat and no longer is can get CAMF "All Clear" alerts. An all-clear never
  touches a live evacuation zone, a fire ellipse, the threat area or the fire,
  within 500 m. That is checked on the rounded ellipses receivers see, so
  safety never rests on a receiver letting a zone override an all-clear. An
  all-clear over ground with fire in it could cost lives: over-warning is
  acceptable, and a false all-clear is not. On the Harcourt day this rule
  allowed none.

A receiver needs only its own GNSS position and the alerts: it finds its zone and
follows the direction until it is clear (`evacuation_guidance`). The sender's
safety check applies exactly that rule.

## A system of last resort

**For a fire, QZSS-EWS is a system of last resort.** Its data rate is tiny:

- The L1S signal carries one 250-bit message a second, shared with QZSS's
  positioning augmentation.
- Alerts (DCX, message type 44) go out about every 2–4 seconds, each
  typically twice.
- That is roughly 7–15 distinct alerts a minute, shared by every alert in the
  whole footprint, Japan and Australia included.

So it complements phone alerts, radio and warning apps, and doesn't replace
them. Its value is reaching people after those have failed, as when fires burn
out mobile towers.

That limit drives the design. Every zone is a message, so accuracy (more zones
following the front, more people given a safe direction) trades against
capacity shared with every other alert on the channel. The planner uses as few
zones as keep everyone clear, and reports who is left at risk when the budget
runs out. A message aimed at one asset costs the same as one for a whole town.
Every receiver gets every message, so no alert is private.

## Prioritising a tiny channel

Messages from outside Japan get no priority on the satellite side. QZSS sends
them "in the order in which they are received … as many times as received"
(IS-QZSS-DCX-004 §4.1.4). So the sender has to prioritise, and must not flood
the queue. Two pieces do that:

- **`reuse_plan`.** Receivers keep an alert until it expires or is replaced.
  While the previous alert's zones still cover the new threat, and every
  receiver following its directions still gets clear, it is kept, and nothing
  new is sent. `plan_timeline(..., reuse=True)` does this at every step.
- **`AlertScheduler`** runs each cycle within a budget of transmissions:
  - It skips messages that are still valid on receivers, and zones inside a
    valid zone with the same direction.
  - It ranks the rest: a crew in imminent danger that can't be reached any
    other way (`crew_in_danger`), then evacuation zones by how soon the fire
    reaches them, then the fire's extent, then all-clears, then refreshes for
    receivers that weren't listening.
  - It fills the budget in that order, repeating a crew's message more, and
    reports what it had to defer.

On the Harcourt day (vehicle profile), reuse kept the existing alert at 14 of
63 steps, with no change in safety: 1.8% of receivers at risk, against 1.9%
without reuse. That saved 24% of the air time, or 45% at a budget of
6 transmissions a cycle. A crew cut off just ahead of the front went out first,
three times, at every budget. `examples/schedule_harcourt.py` reproduces this.

## Example

```python
from shapely.geometry import shape
from qzss_ews_alerting import VEHICLE, evacuation_guidance, plan_alert
from qzss_ews_alerting.planner import camf_messages

plan = plan_alert(fire_polygon, bearing_deg=108, speed_kmh=7.9, horizon_min=15,
                  max_zones=5, profile=VEHICLE)
for z in plan.zones:
    print(z.heading_deg, z.safe, z.unsafe_receivers, "of", z.receivers_checked)
for m in camf_messages(plan, onset_minute_of_week=4335):
    print(m["kind"], m["hex"])  # 122-bit CAMF messages, ready for DCX

guidance = evacuation_guidance(lon, lat, plan.zones, plan.fire_ellipses)
```

`examples/harcourt.py` runs the planner every 5 minutes through the Harcourt fire
of 9 January 2026, in central Victoria. It uses firesatellite.com's
reconstruction, which is not for operational use. It scores each alert against
where the fire actually burned over the next 15 minutes.

## How it maps onto CAMF

| CAMF field | Value |
|---|---|
| A1 message type | Alert, or All Clear |
| A2 country | Australia (10) |
| A3 provider | from the Australian list, for example NSW RFS (9) |
| A4 hazard | Forest fire (0011011) |
| A11 instructions | IC-A-03 + IC-B-29 ("Seek shelter if you cannot leave the area immediately") for zones |
| A12–A16 ellipse | the zone, rounded to CAMF: axes rounded up so it still covers the threat |
| A17–A18 specific settings | B3 secondary ellipse: the evacuation area, at a bearing in 11.25° steps |

- CAMF has no linked messages, so each zone is its own alert with its own onset
  minute, which keeps the alert keys distinct.
- Directions are chosen only from those B3 can express. The safety check runs on
  the rounded ellipses and directions that receivers will actually see.
- On QZSS, CAMF is 122 of the 212 data bits of a DCX message. Outside Japan,
  DCX's 74-bit extension is undefined. A fire extension carrying the fire's
  bearing, speed, forecast horizon and receiver profile could go there.

Sources: *EWSS Common Alert Message Format Specification*, issue 1.2 (March 2026),
and *IS-QZSS-DCX-004* (May 2026).

## Limits

- Routes are straight lines. Vehicles need roads, crews may be off-road, and
  slope matters: fire runs uphill, and moving downhill can be operationally
  dangerous. Routing on an offline map with terrain is the next step.
- The forecast sweeps the fire along one bearing with a fixed spread angle, at
  the front's 90th-percentile speed. A fire behaviour model such as CSIRO's SPARK
  would do better.
- The bit order inside CAMF's specific-settings field is assumed, not specified.
- This is a hackathon prototype, not an operational system.

## Development

```sh
uv sync
uv run python -m pytest
```

## Licence

MIT. See `LICENSE`.
