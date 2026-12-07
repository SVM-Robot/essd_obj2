"""Scene-grouped splitting / folding: leakage and structural invariants."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data_handling.essd_common import (  # noqa: E402
    SPLIT_FIELDS,
    leak_free,
    read_split_csv,
    site_groups,
    write_csv,
    write_json,
)
from src.data_handling.make_folds import main as folds_main  # noqa: E402


def make_row(sample_id: str, scene: str, lat: float, lon: float, boxes: int, split: str = "train_val") -> dict:
    group = 0
    return {
        "sample_id": sample_id,
        "image_path": f"{sample_id}.jpg",
        "xml_path": f"{sample_id}.xml" if boxes else "",
        "class_name": "oil" if boxes else "no_oil",
        "surface_context": "water",
        "sentinel_id": scene,
        "group_id": group,
        "n_boxes": boxes,
        "split": split,
        "_lat": lat,
        "_lon": lon,
    }


def test_site_groups_merges_nearby_scenes_and_keeps_far_apart():
    rows = [
        {"sentinel_id": "A", "center_lat_deg": "10.00", "center_lon_deg": "20.00"},
        {"sentinel_id": "A", "center_lat_deg": "10.00", "center_lon_deg": "20.00"},
        {"sentinel_id": "B", "center_lat_deg": "10.05", "center_lon_deg": "20.00"},  # ~5.5 km
        {"sentinel_id": "C", "center_lat_deg": "40.00", "center_lon_deg": "-70.00"},
    ]
    groups = site_groups(rows, radius_km=13.0)
    assert set(groups) == {"A", "B", "C"}
    assert groups["A"] == groups["B"]
    assert groups["C"] != groups["A"]


def test_radius_separates_scenes_beyond_the_threshold():
    rows = [
        {"sentinel_id": "A", "center_lat_deg": "10.00", "center_lon_deg": "20.00"},
        {"sentinel_id": "B", "center_lat_deg": "10.30", "center_lon_deg": "20.00"},  # ~33 km
    ]
    assert len(set(site_groups(rows, radius_km=13.0).values())) == 2
    assert len(set(site_groups(rows, radius_km=35.0).values())) == 1


def test_split_dataset_is_leak_free_and_balanced(tmp_path, monkeypatch):
    from src.data_handling import split_dataset as sd

    manifest = tmp_path / "manifest.csv"
    fields = [
        "sample_id",
        "image_path",
        "xml_path",
        "image_name",
        "class_name",
        "surface_context",
        "sentinel_id",
        "center_lat_deg",
        "center_lon_deg",
        "width_px",
        "height_px",
    ]
    rows = []
    for i, (scene, lat) in enumerate([("A", 10.0), ("B", 10.05), ("C", 40.0), ("D", 41.0), ("E", -20.0)]):
        rows.append(
            {
                "sample_id": f"s{i}",
                "image_path": f"img/s{i}.jpg",
                "xml_path": "",
                "image_name": f"s{i}.jpg",
                "class_name": "no_oil",
                "surface_context": "water",
                "sentinel_id": scene,
                "center_lat_deg": lat,
                "center_lon_deg": 20.0,
                "width_px": 640,
                "height_px": 640,
            }
        )
    write_csv(manifest, rows, fields)

    out = tmp_path / "splits"
    monkeypatch.setattr(
        sys,
        "argv",
        ["split_dataset", "--manifest-csv", str(manifest), "--data-root", str(tmp_path), "--out", str(out)],
    )
    sd.main()

    written = read_split_csv(out / "train_val_test.csv")
    assert len(written) == len(rows)
    assert leak_free(written)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["leak_free"] is True

    # the two nearby scenes must land in the same split
    by_scene = {r["sentinel_id"]: r["split"] for r in written}
    assert by_scene["A"] == by_scene["B"]


def _fold_inputs(tmp_path: Path) -> Path:
    """A 6-sample, 3-group split CSV that make_folds can consume."""
    splits = tmp_path / "splits"
    rows = [
        make_row("s0", "A", 10.0, 20.0, 2),
        make_row("s1", "A", 10.0, 20.0, 1),
        make_row("s2", "B", 10.05, 20.0, 0),
        make_row("s3", "C", 40.0, -70.0, 3),
        make_row("s4", "D", 41.0, -70.0, 1, split="test"),
        make_row("s5", "E", -20.0, 15.0, 0, split="test"),
    ]
    for r in rows:
        r.pop("_lat")
        r.pop("_lon")
    groups = {"A": 0, "B": 0, "C": 1, "D": 2, "E": 3}
    for r in rows:
        r["group_id"] = groups[r["sentinel_id"]]
    write_csv(splits / "train_val_test.csv", rows, SPLIT_FIELDS)
    write_json(splits / "summary.json", {"leak_free": True})
    return splits


def test_make_folds_gives_one_role_per_sample_and_keeps_test(tmp_path, monkeypatch):
    splits = _fold_inputs(tmp_path)
    out = splits / "folds"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "make_folds",
            "--data-root",
            str(tmp_path),
            "--splits-dir",
            str(splits),
            "--out",
            str(out),
            "--n-folds",
            "2",
        ],
    )
    folds_main()

    base = read_split_csv(splits / "train_val_test.csv")
    tv_ids = sorted(r["sample_id"] for r in base if r["split"] == "train_val")
    test_ids = sorted(r["sample_id"] for r in base if r["split"] == "test")
    assert (out / "READY").exists()

    for k in range(2):
        fold = read_split_csv(out / f"fold_{k}.csv")
        assert sorted(r["sample_id"] for r in fold if r["split"] != "test") == tv_ids
        assert sorted(r["sample_id"] for r in fold if r["split"] == "test") == test_ids
        roles: dict[str, set[str]] = {}
        for r in fold:
            if r["split"] != "test":
                roles.setdefault(r["group_id"], set()).add(r["split"])
        assert all(len(v) == 1 for v in roles.values())
        assert any("val" in v for v in roles.values())

    # idempotent: a second run leaves the files alone
    before = (out / "fold_0.csv").read_text()
    folds_main()
    assert (out / "fold_0.csv").read_text() == before


def test_make_folds_rejects_a_group_straddling_train_and_val(tmp_path, monkeypatch):
    splits = _fold_inputs(tmp_path)
    out = splits / "folds"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "make_folds",
            "--data-root",
            str(tmp_path),
            "--splits-dir",
            str(splits),
            "--out",
            str(out),
            "--n-folds",
            "2",
        ],
    )
    import src.data_handling.make_folds as mf

    original_check = mf.check

    def corrupt(rows, out_dir, fold_names, n_folds):
        fold = read_split_csv(out_dir / "fold_0.csv")
        for r in fold:
            if r["sample_id"] == "s0":
                r["split"] = "val" if r["split"] == "train" else "train"
        write_csv(out_dir / "fold_0.csv", fold, SPLIT_FIELDS)
        original_check(rows, out_dir, fold_names, n_folds)

    monkeypatch.setattr(mf, "check", corrupt)
    with pytest.raises(RuntimeError, match="straddles"):
        folds_main()
