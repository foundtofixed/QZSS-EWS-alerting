"""Encode alerts as CAMF messages: the 122-bit Common Alert Message Format.

CAMF is the alert format shared by Galileo's Emergency Warning Satellite Service
and QZSS's DCX service. It is defined in "Emergency Warning Satellite Service –
Common Alert Message Format Specification", issue 1.2 (March 2026). QZSS carries a
CAMF message in 122 of the 212 data bits of each DCX message (IS-QZSS-DCX-004).

Each evacuation zone is sent as one alert:

- the **main ellipse** is the zone;
- the **secondary ellipse** (specific settings B3) marks the evacuation area, and
  its bearing from the main ellipse carries the zone's direction;
- the instructions are IC-A-03 ("leave the area immediately and reach the
  evacuation point indicated by the area plotted in yellow") and IC-B-29 ("Seek
  shelter if you cannot leave the area immediately").

CAMF has no linked messages, and one provider cannot send two alerts with the same
key (country, provider, hazard and onset time). So each zone gets its own onset
minute.

Ellipses are rounded to what CAMF can express before anything is checked: centres
to about 305 m, axes up a logarithmic table, azimuths to 2.8125 degrees, and the
secondary ellipse's bearing to 11.25 degrees. Axes round up so the rounded ellipse
still covers what it was fitted to.

Bits are written most significant first. Within the 15 specific-settings bits,
field C7 is taken to come first: the specification does not say which end its
"bit 0" is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .ellipse import Ellipse, LocalEllipse, _ellipse_points, _inside
from .frame import LocalFrame

# A2: country or region. A3: provider (the Australian list in IS-QZSS-DCX-004 Table 4.2-6).
AUSTRALIA = 10
PROVIDERS = {"NEMA": 1, "BOM": 2, "GA": 4, "CSIRO": 5, "Resilience NSW": 7, "SES NSW": 8, "NSW RFS": 9}
# A4: hazard category and type.
FOREST_FIRE = 0b0011011
STRUCTURE_FIRE = 0b0011111  # "Structure fire / industrial fire"
# A1: message type.
ALERT, UPDATE, ALL_CLEAR = 0b01, 0b10, 0b11
# A5: severity.
UNKNOWN, MODERATE, SEVERE, EXTREME = 0, 1, 2, 3
# A11: international instruction library, List A then List B.
IC_A_03 = 0b00010  # leave immediately and reach the evacuation point plotted in yellow
IC_A_28 = 0b11011  # avoid the danger area
IC_A_32 = 0b11111  # conditions have improved: no longer expected to meet alert criteria
IC_B_07 = 0b00110  # pay attention to announcements by police, fire brigade and officials
IC_B_29 = 0b11100  # seek shelter if you cannot leave the area immediately

# A14 and A15: the axis table, in kilometres.
_LMIN_KM = 0.2161998631
_LMAX_KM = 2500.0
AXIS_M = [1000.0 * 10 ** (math.log10(_LMIN_KM) + (i / 31) * (math.log10(_LMAX_KM) - math.log10(_LMIN_KM))) for i in range(32)]

SECONDARY_BEARING_STEP = 11.25  # degrees: B3 field C9


def _lat_code(lat: float) -> int:
    return int(round((lat + 90.0) * (2 ** 16 - 1) / 180.0))


def _lat_value(code: int) -> float:
    return -90.0 + code * 180.0 / (2 ** 16 - 1)


def _lon_code(lon: float) -> int:
    return int(round((lon + 180.0) * (2 ** 17 - 1) / 360.0))


def _lon_value(code: int) -> float:
    return -180.0 + code * 360.0 / (2 ** 17 - 1)


def _azimuth_code(compass_deg: float) -> int:
    """CAMF measures the major axis from East towards North, in [-90, 90)."""
    camf = ((90.0 - compass_deg) + 90.0) % 180.0 - 90.0
    return int(round((camf + 90.0) * 64 / 180.0)) % 64


def _azimuth_value(code: int) -> float:
    """The compass azimuth, in [0, 180), of a CAMF azimuth code."""
    camf = -90.0 + code * 180.0 / 64
    return (90.0 - camf) % 180.0


def _axis_code_up(metres: float) -> int:
    for i, v in enumerate(AXIS_M):
        if v >= metres:
            return i
    return 31


@dataclass(frozen=True)
class CamfEllipse:
    """An ellipse as CAMF codes, and the ellipse those codes describe."""

    lat_code: int
    lon_code: int
    major_code: int
    minor_code: int
    azimuth_code: int

    @property
    def ellipse(self) -> Ellipse:
        return Ellipse(
            _lon_value(self.lon_code), _lat_value(self.lat_code),
            AXIS_M[self.major_code], AXIS_M[self.minor_code], _azimuth_value(self.azimuth_code),
        )


def quantise(e: Ellipse) -> CamfEllipse:
    """Round an ellipse to CAMF codes, growing the axes until the rounded ellipse
    still covers the original."""
    lat_c, lon_c, az_c = _lat_code(e.lat), _lon_code(e.lon), _azimuth_code(e.azimuth_deg)
    centre_lat, centre_lon, az = _lat_value(lat_c), _lon_value(lon_c), _azimuth_value(az_c)
    frame = LocalFrame(centre_lon, centre_lat)
    ox, oy = frame.xy(e.lon, e.lat)
    boundary = _ellipse_points(ox, oy, e.semi_major_m, e.semi_minor_m, e.azimuth_deg, 72)
    major, minor = _axis_code_up(e.semi_major_m), _axis_code_up(e.semi_minor_m)
    while True:
        trial = Ellipse(0, 0, AXIS_M[major], AXIS_M[minor], az)
        if _inside(boundary[:, 0], boundary[:, 1], 0.0, 0.0, trial).all() or (major == 31 and minor == 31):
            return CamfEllipse(lat_c, lon_c, major, minor, az_c)
        if minor < major:
            minor += 1
        else:
            major += 1


def quantise_local(e: LocalEllipse, frame: LocalFrame) -> LocalEllipse:
    """The CAMF-rounded version of an ellipse in a metric frame, in the same frame."""
    q = quantise(e.to_ellipse(frame)).ellipse
    cx, cy = frame.xy(q.lon, q.lat)
    return LocalEllipse(float(cx), float(cy), q.semi_major_m, q.semi_minor_m, q.azimuth_deg)


def sendable_headings(major_azimuth_deg: float) -> list[float]:
    """The compass headings a B3 secondary ellipse can point along, for a main
    ellipse whose major axis has this compass azimuth."""
    return [(major_azimuth_deg - k * SECONDARY_BEARING_STEP) % 360.0 for k in range(32)]


def _secondary_bearing_code(major_azimuth_deg: float, heading_deg: float) -> int:
    # C9 is counted from East towards North (anticlockwise), relative to the main major axis.
    return int(round(((major_azimuth_deg - heading_deg) % 360.0) / SECONDARY_BEARING_STEP)) % 32


def secondary_ellipse(main: Ellipse, heading_deg: float, shift: int = 2, scale: int = 1) -> Ellipse:
    """The B3 secondary ellipse: ``shift`` x the main semi-major axis along
    ``heading_deg``, scaled by (scale + 1) / 4, with its major axis along that line."""
    d = shift * main.semi_major_m
    factor = (scale + 1) / 4.0
    frame = main.frame()
    lon, lat = frame.lonlat(d * math.sin(math.radians(heading_deg)), d * math.cos(math.radians(heading_deg)))
    return Ellipse(float(lon), float(lat), main.semi_major_m * factor, main.semi_minor_m * factor, heading_deg % 180.0)


@dataclass(frozen=True)
class CamfMessage:
    bits: str  # 122 characters, "0" or "1"

    @property
    def hex(self) -> str:
        """The 122 bits padded with two zero bits to 31 hexadecimal digits."""
        return f"{int(self.bits + '00', 2):031X}"


def _field(value: int, width: int) -> str:
    if not 0 <= value < 2 ** width:
        raise ValueError(f"{value} does not fit in {width} bits")
    return format(value, f"0{width}b")


def encode(
    ellipse: CamfEllipse,
    message_type: int = ALERT,
    provider: int = PROVIDERS["NEMA"],
    hazard: int = FOREST_FIRE,
    severity: int = EXTREME,
    onset_minute_of_week: int = 0,
    duration: int = 0b01,
    instructions: tuple[int, int] = (IC_A_03, IC_B_29),
    heading_deg: float | None = None,
    shift: int = 2,
    scale: int = 1,
) -> CamfMessage:
    """Encode one alert. With ``heading_deg``, the specific settings carry a B3
    secondary ellipse pointing that way (the evacuation area); without it, they are
    B1 with no refinement."""
    main = ellipse.ellipse
    if heading_deg is None:
        specific_type, specific = 0b00, "0" * 15
    else:
        specific_type = 0b10
        specific = (_field(shift, 2) + _field(scale, 3)
                    + _field(_secondary_bearing_code(main.azimuth_deg, heading_deg), 5) + _field(0, 5))
    bits = "".join([
        _field(message_type, 2),
        _field(AUSTRALIA, 9),
        _field(provider, 5),
        _field(hazard, 7),
        _field(severity, 2),
        _field(0, 1),  # onset this week
        _field(onset_minute_of_week % 10080 + 1, 14),
        _field(duration, 2),
        _field(0, 1),  # international library
        _field(0, 3),  # library version 1
        _field(instructions[0], 5) + _field(instructions[1], 5),
        _field(ellipse.lat_code, 16),
        _field(ellipse.lon_code, 17),
        _field(ellipse.major_code, 5),
        _field(ellipse.minor_code, 5),
        _field(ellipse.azimuth_code, 6),
        _field(specific_type, 2),
        specific,
    ])
    assert len(bits) == 122
    return CamfMessage(bits)


def decode(bits: str) -> dict:
    """Decode a 122-bit CAMF message into its fields, the main ellipse and, for B3,
    the evacuation heading and secondary ellipse."""
    if len(bits) != 122:
        raise ValueError("a CAMF message is 122 bits")
    widths = [("message_type", 2), ("country", 9), ("provider", 5), ("hazard", 7), ("severity", 2),
              ("onset_week", 1), ("onset_time", 14), ("duration", 2), ("library_type", 1),
              ("library_version", 3), ("list_a", 5), ("list_b", 5), ("lat_code", 16), ("lon_code", 17),
              ("major_code", 5), ("minor_code", 5), ("azimuth_code", 6), ("specific_type", 2), ("specific", 15)]
    out, pos = {}, 0
    for name, w in widths:
        out[name] = int(bits[pos:pos + w], 2)
        pos += w
    main = CamfEllipse(out["lat_code"], out["lon_code"], out["major_code"], out["minor_code"], out["azimuth_code"]).ellipse
    out["ellipse"] = main
    if out["specific_type"] == 0b10:
        s = format(out["specific"], "015b")
        shift, scale, bearing = int(s[0:2], 2), int(s[2:5], 2), int(s[5:10], 2)
        heading = (main.azimuth_deg - bearing * SECONDARY_BEARING_STEP) % 360.0
        out["heading_deg"] = heading
        out["secondary"] = secondary_ellipse(main, heading, shift, scale)
    return out
