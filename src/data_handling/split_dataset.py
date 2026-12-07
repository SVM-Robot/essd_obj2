"""Step 1a: scene-grouped, leakage-free ``train_val`` / ``test`` split.

Usage::

    python -m src.data_handling.split_dataset --data-root /path/to/data --out splits
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .essd_common import (
    SPLIT_FIELDS,
    assign_groups,
    group_features,
    leak_free,
    read_manifest,
    read_voc_boxes,
    site_groups,
    summary_line,
    write_csv,
    write_json,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest-csv", default=None, help="default: <data-root>/essd_dartis/manifest.csv")
    p.add_argument("--data-root", required=True, help="folder the emitted image_path/xml_path are relative to")
    p.add_argument("--out", default="splits")
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--radius-km", type=float, default=13.0)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def resolve_input(path_str: str, data_root: Path, manifest: Path) -> Path | None:
    """Absolute location of a manifest path string.

    Manifest paths are relative to ``--data-root``; the manifest's own folder is
    accepted as a fallback so a manifest stored next to the images also works.
    """
    if not path_str:
        return None
    p = Path(path_str)
    if p.is_absolute():
        return p
    for base in (data_root, manifest.parent):
        if (base / p).exists():
            return base / p
    raise FileNotFoundError(f"cannot find {path_str!r} under {data_root} or {manifest.parent}")


def rebase(path_str: str, data_root: Path, manifest: Path) -> str:
    """Manifest path -> path relative to ``data_root`` (as written into the split CSV).

    Purely a path operation: no existence check, so a manifest can be split before
    the images are copied to their final location.
    """
    if not path_str:
        return ""
    p = Path(path_str)
    if p.is_absolute():
        abs_path = p
    else:
        # the manifest usually stores paths relative to --data-root; accept paths
        # relative to the manifest's own folder as a fallback
        for base in (data_root, manifest.parent):
            if (base / p).exists():
                abs_path = base / p
                break
        else:
            abs_path = data_root / p
    try:
        return abs_path.resolve().relative_to(data_root.resolve()).as_posix()
    except ValueError:
        return str(abs_path)


def main() -> None:
    args = parse_args()
    manifest = Path(args.manifest_csv) if args.manifest_csv else Path(args.data_root) / "essd_dartis" / "manifest.csv"
    data_root = Path(args.data_root)
    out = Path(args.out)

    rows = read_manifest(manifest)
    boxes_of = {}
    for row in rows:
        xml_abs = resolve_input(row["xml_path"], data_root, manifest)
        boxes_of[row["sample_id"]] = len(read_voc_boxes(xml_abs))

    scene_to_group = site_groups(rows, radius_km=args.radius_km)
    features = group_features(rows, scene_to_group, boxes_of)
    groups = assign_groups(features, {"train_val": 1.0 - args.test_frac, "test": args.test_frac}, args.seed)

    out_rows = []
    for row in rows:
        g = scene_to_group[row["sentinel_id"]]
        out_rows.append(
            {
                "sample_id": row["sample_id"],
                "image_path": rebase(row["image_path"], data_root, manifest),
                "xml_path": rebase(row["xml_path"], data_root, manifest),
                "class_name": row["class_name"],
                "surface_context": row["surface_context"],
                "sentinel_id": row["sentinel_id"],
                "group_id": g,
                "n_boxes": boxes_of[row["sample_id"]],
                "split": groups[g],
            }
        )

    write_csv(out / "train_val_test.csv", out_rows, SPLIT_FIELDS)

    group_rows = []
    for g, f in sorted(features.items()):
        group_rows.append(
            {
                "group_id": g,
                "n_images": f["n_images"],
                "n_oil_images": f["n_oil_images"],
                "n_boxes": f["n_boxes"],
                "split": groups[g],
                "center_lat": f"{f['lat']:.6f}",
                "center_lon": f"{f['lon']:.6f}",
            }
        )
    write_csv(
        out / "site_groups.csv",
        group_rows,
        ["group_id", "n_images", "n_oil_images", "n_boxes", "split", "center_lat", "center_lon"],
    )

    counts: dict[str, dict] = {}
    for row in out_rows:
        d = counts.setdefault(row["split"], {"n_images": 0, "n_oil_images": 0, "n_boxes": 0, "n_groups": set()})
        d["n_images"] += 1
        d["n_boxes"] += row["n_boxes"]
        d["n_oil_images"] += 1 if row["n_boxes"] else 0
        d["n_groups"].add(row["group_id"])
    summary = {
        "n_images": len(out_rows),
        "n_groups": len(features),
        "radius_km": args.radius_km,
        "test_frac": args.test_frac,
        "seed": args.seed,
        "splits": {
            k: {
                "n_images": v["n_images"],
                "n_oil_images": v["n_oil_images"],
                "n_boxes": v["n_boxes"],
                "n_groups": len(v["n_groups"]),
            }
            for k, v in sorted(counts.items())
        },
        "leak_free": leak_free(out_rows),
    }
    write_json(out / "summary.json", summary)

    if not summary["leak_free"]:
        raise RuntimeError("split is not leakage-free: a group appears in more than one split")
    empty = [k for k, v in summary["splits"].items() if v["n_images"] == 0]
    if empty:
        raise RuntimeError(f"empty split(s): {', '.join(empty)}")

    print(summary_line(out_rows))
    print(f"leak_free={summary['leak_free']} groups={len(features)}")
    print(f"wrote {out / 'train_val_test.csv'}, {out / 'site_groups.csv'}, {out / 'summary.json'}")


if __name__ == "__main__":
    main()
