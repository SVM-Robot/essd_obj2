"""Canonical Sentinel-1 look geometry for the DARTIS-2019 oil-slick chips.

Pure functions, no I/O. Both the wind-signal notebook and any future wind
conditioning pass import this module so that the pass-direction bucket, the
look azimuth and the along/cross-look decomposition cannot drift between them.

Why a look-relative frame: the geographic ``(u10, v10)`` direction let the
sibling ``unet-v2`` FiLM head memorize scenes; only the geometry of the wind
relative to the SAR range direction governs how much of the surface roughness
(and therefore the Bragg backscatter the detector sees) the wind removes. The
two numbers the conditioning pass consumes are the along-look and cross-look
wind components, not ``u``/``v``.

The formulas are the standard right-looking, near-polar approximations: the
ground-track azimuth from north is ``A = asin(cos(i)/cos(lat))`` for the
ascending node (with ``i`` the orbit inclination), the look is 90 deg to the
right of the heading, and ``(east, north)`` components are decomposed onto
that look vector. They ignore Earth curvature and the small range-direction
change across the IW swath; both are well below the wind product's own error.
"""

from __future__ import annotations

import math

#: UTC hour of a DARTIS chip's acquisition -> Sentinel-1 pass direction. The
#: 2019 chips fall in exactly two buckets: 03-04 h UTC (dawn, descending) and
#: 15-16 h UTC (dusk, ascending) local equator cross ≈ 06:00/18:00.
PASS_BY_HOUR: dict[int, str] = {
    3: "descending",
    4: "descending",
    15: "ascending",
    16: "ascending",
}

#: Sentinel-1 (A/B) orbit inclination in degrees; both satellites are equal.
S1_INCLINATION_DEG = 98.18


def pass_from_hour(hour: int) -> str:
    """Sentinel-1 pass direction for a UTC acquisition hour.

    ``"descending"`` for the 03-04 h dawn bucket, ``"ascending"`` for the
    15-16 h dusk bucket. Raises ``KeyError`` for any other hour: a third
    bucket means the orbit assumption is wrong, which must be resolved from
    the absolute orbit number, never by extending the table by hand.
    """
    try:
        return PASS_BY_HOUR[int(hour)]
    except (KeyError, TypeError, ValueError) as exc:
        raise KeyError(
            f"no DARTIS pass bucket for UTC hour {hour!r}; "
            f"expected one of {sorted(PASS_BY_HOUR)}"
        ) from exc


def look_azimuth_deg(lat_deg: float, ascending: bool) -> float:
    """Azimuth (0 = N, 90 = E) of the SAR range/look direction.

    Right-looking near-polar geometry: ascending ground-track azimuth is
    ``A = degrees(asin(cos(i)/cos(lat)))``; the heading is ``A`` on ascending
    passes and ``180 - A`` on descending ones, and the look points 90 deg to
    the right of it. At 33 deg N this gives 80.23 deg (ascending) and
    279.77 deg (descending) - at neither latitude is it a cardinal, so do not
    collapse it to 90/270.
    """
    track = math.degrees(
        math.asin(math.cos(math.radians(S1_INCLINATION_DEG)) / math.cos(math.radians(lat_deg)))
    )
    heading = track if ascending else 180.0 - track
    return (heading + 90.0) % 360.0


def look_frame_components(u: float, v: float, look_azimuth_deg: float) -> tuple[float, float]:
    """Wind ``(east, north)`` in m/s -> ``(along-look, cross-look)`` m/s.

    The look unit vector in ENU is ``(sin(az), cos(az))``; the along component
    is the projection of the wind onto it and the cross component is the
    projection onto ``(-cos(az), sin(az))`` (90 deg clockwise). The map is a
    rotation, so it preserves the wind speed.
    """
    az = math.radians(look_azimuth_deg)
    look_e, look_n = math.sin(az), math.cos(az)
    along = u * look_e + v * look_n
    cross = -u * look_n + v * look_e
    return along, cross
