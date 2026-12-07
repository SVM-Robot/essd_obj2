"""Shared split logic for the ESSD/DARTIS 2019 oil-slick detection project.

Every function here is dataset-agnostic in the sense that it only reads the columns
listed in :data:`REQUIRED_MANIFEST_COLUMNS`; the manifest produced by the DARTIS
preparation step provides them.

The grouping/assignment scheme is the one already used in this repository by
``code/scripts/build_vnmkj_splits.py`` (union-find over scene centres, grid-bucketed
spatial edges, ratio-based greedy fill) so both projects split leakage-free in the
same way.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

REQUIRED_MANIFEST_COLUMNS = (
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
)

SPLIT_FIELDS = (
    "sample_id",
    "image_path",
    "xml_path",
    "class_name",
    "surface_context",
    "sentinel_id",
    "group_id",
    "n_boxes",
    "split",
)


def read_manifest(path: str | Path) -> list[dict]:
    """Read the manifest CSV, raising if any required column is missing."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise RuntimeError(f"empty manifest: {path}")
    missing = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in rows[0]]
    if missing:
        raise RuntimeError(f"manifest {path} is missing columns: {', '.join(missing)}")
    return rows


def read_voc_boxes(xml_path: str | Path | None) -> list[tuple[float, float, float, float]]:
    """Parse ``<object><bndbox>`` boxes as ``(xmin, ymin, xmax, ymax)`` in pixels.

    ``xml_path`` empty or ``None`` (a ``no_oil`` sample) yields an empty list.
    """
    if not xml_path:
        return []
    root = ElementTree.parse(xml_path).getroot()
    boxes = []
    for obj in root.findall("object"):
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        boxes.append(
            (
                float(bnd.findtext("xmin")),
                float(bnd.findtext("ymin")),
                float(bnd.findtext("xmax")),
                float(bnd.findtext("ymax")),
            )
        )
    return boxes


def _km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle-ish distance in km between two (lat, lon) points."""
    mid = math.radians((a[0] + b[0]) / 2)
    return math.hypot((a[0] - b[0]) * 111.0, (a[1] - b[1]) * 111.0 * math.cos(mid))


def scene_centres(rows: list[dict]) -> dict[str, tuple[float, float]]:
    """``sentinel_id -> (lat, lon)`` patch centre of the acquisition.

    Chips of one acquisition share the patch; the first row's centre is taken so the
    value is exactly one of the manifest's coordinates (deterministic, no averaging).
    """
    centres: dict[str, tuple[float, float]] = {}
    for row in rows:
        centres.setdefault(
            row["sentinel_id"], (float(row["center_lat_deg"]), float(row["center_lon_deg"]))
        )
    return centres


def site_groups(rows: list[dict], radius_km: float = 13.0) -> dict[str, int]:
    """``sentinel_id -> group_id``: scenes within ``radius_km`` share a group.

    All chips of one acquisition are inherently in the same group.  Two scenes are
    merged when their patch centres are within ``radius_km`` (grid-bucketed
    neighbour search, 0.5 deg cells).  Group ids are renumbered ``0..G-1`` by first
    appearance in sorted ``sentinel_id`` order, so the mapping is deterministic.
    """
    centres = scene_centres(rows)
    scenes = sorted(centres)
    parent = {s: s for s in scenes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    cell = 0.5
    grid: dict[tuple[int, int], list[str]] = defaultdict(list)
    for s in scenes:
        lat, lon = centres[s]
        grid[(int(lat // cell), int(lon // cell))].append(s)
    for s in scenes:
        lat, lon = centres[s]
        gi, gj = int(lat // cell), int(lon // cell)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for t in grid.get((gi + di, gj + dj), ()):
                    if t != s and _km(centres[s], centres[t]) <= radius_km:
                        union(s, t)

    root_to_gid: dict[str, int] = {}
    return {s: root_to_gid.setdefault(find(s), len(root_to_gid)) for s in scenes}


def group_features(rows: list[dict], scene_to_group: dict[str, int], boxes_of: dict[str, int]) -> dict[int, dict]:
    """Per-group aggregates over the image rows.

    ``boxes_of`` maps ``sample_id -> number of VOC boxes`` (0 for ``no_oil``).
    """
    feat: dict[int, dict] = {}
    for row in rows:
        g = scene_to_group[row["sentinel_id"]]
        f = feat.setdefault(
            g,
            {"n_images": 0, "n_oil_images": 0, "n_boxes": 0, "has_oil": False, "lat": 0.0, "lon": 0.0, "_n_coords": 0},
        )
        n_boxes = boxes_of.get(row["sample_id"], 0)
        f["n_images"] += 1
        f["n_boxes"] += n_boxes
        if n_boxes:
            f["n_oil_images"] += 1
            f["has_oil"] = True
        if "center_lat_deg" in row:
            f["lat"] += float(row["center_lat_deg"])
            f["lon"] += float(row["center_lon_deg"])
            f["_n_coords"] += 1
    for f in feat.values():
        if f["_n_coords"]:
            f["lat"] /= f["_n_coords"]
            f["lon"] /= f["_n_coords"]
        f.pop("_n_coords")
    return feat


def assign_groups(features: dict[int, dict], targets: dict[str, float], seed: int = 0) -> dict[int, str]:
    """Greedy largest-first fill of groups into ``targets`` (split name -> fraction).

    Balances *fill ratios* rather than squared errors, so huge groups do not
    dominate and the smallest groups land in whichever bucket lags most.  Two
    quantities are balanced: image count and box mass.  ``seed`` only breaks ties
    between groups of identical image count, so results are reproducible.
    """
    total_images = max(1, sum(f["n_images"] for f in features.values()))
    total_boxes = max(1, sum(f["n_boxes"] for f in features.values()))
    buckets = {k: {"n_images": 0, "n_boxes": 0} for k in targets}
    keys = sorted(features, key=lambda g: (-features[g]["n_images"], g))
    rng = random.Random(seed)
    # shuffle within equal-size runs so `seed` selects among equally large groups
    shuffled: list[int] = []
    i = 0
    while i < len(keys):
        j = i
        while j < len(keys) and features[keys[j]]["n_images"] == features[keys[i]]["n_images"]:
            j += 1
        run = keys[i:j]
        rng.shuffle(run)
        shuffled.extend(run)
        i = j
    keys = shuffled

    def key_for(k: str, fg: dict) -> tuple[float, float]:
        b = buckets[k]
        ratios = [
            (b["n_images"] + fg["n_images"]) / (targets[k] * total_images),
            (b["n_boxes"] + fg["n_boxes"]) / (targets[k] * total_boxes),
        ]
        return (max(ratios), sum(ratios))

    assign_of: dict[int, str] = {}
    for g in keys:
        fg = features[g]
        k = min(targets, key=lambda kk: key_for(kk, fg))
        assign_of[g] = k
        buckets[k]["n_images"] += fg["n_images"]
        buckets[k]["n_boxes"] += fg["n_boxes"]
    return assign_of


def write_csv(path: str | Path, rows: list[dict], fieldnames: tuple[str, ...] | list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def read_split_csv(path: str | Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def leak_free(rows: list[dict]) -> bool:
    """True when no ``group_id`` occurs under more than one ``split`` value."""
    seen: dict[str, str] = {}
    for row in rows:
        g, s = row["group_id"], row["split"]
        if seen.setdefault(g, s) != s:
            return False
    return True


def summary_line(rows: list[dict]) -> str:
    """Per-split counts as a single readable line (images, groups, oil images, boxes)."""
    per: dict[str, dict] = {}
    for row in rows:
        s = row["split"]
        d = per.setdefault(s, {"images": 0, "groups": set(), "oil_images": 0, "boxes": 0})
        d["images"] += 1
        d["groups"].add(row["group_id"])
        n = int(row["n_boxes"])
        d["boxes"] += n
        if n:
            d["oil_images"] += 1
    parts = []
    for s in sorted(per):
        d = per[s]
        parts.append(
            f"{s}: images={d['images']} groups={len(d['groups'])} "
            f"oil_images={d['oil_images']} boxes={d['boxes']}"
        )
    return " | ".join(parts)


def write_json(path: str | Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
