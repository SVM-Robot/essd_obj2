"""Sentinel-1 look geometry: pin the constants and the pass-direction assumption.

Hermetic: pure math plus the committed ``splits/train_val_test.csv``. Pins the
two load-bearing constants (the 33 N look azimuth, the rotation convention) so
the future wind-conditioning pass cannot silently change them, and checks the
assumption the whole look-relative feature rests on - that every DARTIS 2019
chip's acquisition UTC hour sits in one of the two pass buckets - against the
committed split itself.
"""

from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.wind_geometry import (  # noqa: E402
    PASS_BY_HOUR,
    look_azimuth_deg,
    look_frame_components,
    pass_from_hour,
)

SPLIT_CSV = REPO / "splits/train_val_test.csv"
_SENTINEL_DATETIME = re.compile(r"^\d{8}T\d{6}$")
EXPECTED_PASS_COUNTS = {"descending": 1995, "ascending": 1660}


def test_look_azimuth_at_33n_is_not_a_cardinal() -> None:
    ascending = look_azimuth_deg(33.0, ascending=True)
    descending = look_azimuth_deg(33.0, ascending=False)
    assert ascending == pytest.approx(80.23, abs=0.05)
    assert descending == pytest.approx(279.77, abs=0.05)
    # A "simplification" to 90/270 must fail this test.
    assert abs(ascending - 90.0) > 1.0
    assert abs(descending - 270.0) > 1.0
    # Descending look is the reflection of ascending about north/south.
    assert descending == pytest.approx((360.0 - ascending) % 360.0, abs=1e-9)

@pytest.mark.parametrize("hour,expected", [(3, "descending"), (4, "descending"), (15, "ascending"), (16, "ascending")])
def test_pass_from_hour_buckets(hour: int, expected: str) -> None:
    assert pass_from_hour(hour) == expected
    assert PASS_BY_HOUR[hour] == expected


@pytest.mark.parametrize("hour", [0, 6, 12, 18, 23])
def test_pass_from_hour_rejects_other_hours(hour: int) -> None:
    with pytest.raises(KeyError):
        pass_from_hour(hour)


def test_look_frame_is_a_rotation() -> None:
    along, cross = look_frame_components(1.0, 0.0, 80.23)
    assert math.hypot(along, cross) == pytest.approx(1.0, abs=1e-12)
    # (sin az, cos az) look vector: a pure eastward wind projects almost fully
    # along the look, and onto -cos(az) across it.
    assert along == pytest.approx(math.sin(math.radians(80.23)), abs=1e-9)
    assert cross == pytest.approx(-math.cos(math.radians(80.23)), abs=1e-9)
    # Norm preserved for an arbitrary wind vector.
    u, v = 3.0, -4.0
    a2, c2 = look_frame_components(u, v, 137.5)
    assert math.hypot(a2, c2) == pytest.approx(math.hypot(u, v), abs=1e-12)


@pytest.mark.parametrize(
    "az,u,v,exp_along,exp_cross",
    [
        (0.0, 1.0, 0.0, 0.0, -1.0),    # look N: eastward wind is fully cross (-u)
        (0.0, 0.0, 1.0, 1.0, 0.0),     # look N: northward wind is fully along
        (90.0, 1.0, 0.0, 1.0, 0.0),    # look E
        (90.0, 0.0, 1.0, 0.0, 1.0),
        (180.0, 0.0, 1.0, -1.0, 0.0),  # look S
        (270.0, 1.0, 0.0, -1.0, 0.0),  # look W
    ],
)
def test_look_frame_cardinal_cases(az: float, u: float, v: float, exp_along: float, exp_cross: float) -> None:
    along, cross = look_frame_components(u, v, az)
    assert along == pytest.approx(exp_along, abs=1e-12)
    assert cross == pytest.approx(exp_cross, abs=1e-12)


def test_split_hours_are_exactly_the_two_pass_buckets() -> None:
    hours: list[int] = []
    with open(SPLIT_CSV, newline="") as fh:
        for row in csv.DictReader(fh):
            token = next(t for t in row["sentinel_id"].split("_") if _SENTINEL_DATETIME.match(t))
            hours.append(int(token[9:11]))

    assert len(hours) == 3655
    assert set(hours) <= set(PASS_BY_HOUR), f"unexpected acquisition hours: {sorted(set(hours) - set(PASS_BY_HOUR))}"

    counts = {"descending": 0, "ascending": 0}
    for hour in hours:
        counts[pass_from_hour(hour)] += 1
    assert counts == EXPECTED_PASS_COUNTS
    assert all(counts.values())
