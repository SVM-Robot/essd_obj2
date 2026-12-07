"""Step 1b: 5 leakage-free folds of the ``train_val`` split.

Reads ``<splits-dir>/train_val_test.csv`` (produced by
``src.data_handling.split_dataset``) and writes ``fold_0..fold_{K-1}.csv`` where the
``split`` column is ``train`` / ``val`` for the ``train_val`` rows and unchanged
(``test``) otherwise.  Groups are never mixed between ``train`` and ``val``.

Usage::

    python -m src.data_handling.make_folds --data-root /path/to/data
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .essd_common import (
    SPLIT_FIELDS,
    assign_groups,
    group_features,
    read_split_csv,
    summary_line,
    write_csv,
    write_json,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True, help="unused by the math; kept for CLI symmetry with split_dataset")
    p.add_argument("--splits-dir", default="splits")
    p.add_argument("--out", default=None, help="default: <splits-dir>/folds")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--radius-km", type=float, default=13.0, help="recorded for provenance; grouping comes from the split CSV")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    splits_dir = Path(args.splits_dir)
    out = Path(args.out) if args.out else splits_dir / "folds"
    ready = out / "READY"
    if ready.exists():
        print(f"{ready} exists - folds already built, nothing to do")
        return

    rows = read_split_csv(splits_dir / "train_val_test.csv")
    test_rows = [r for r in rows if r["split"] == "test"]
    tv_rows = [r for r in rows if r["split"] == "train_val"]
    if not tv_rows:
        raise RuntimeError(f"no train_val rows in {splits_dir / 'train_val_test.csv'}")

    boxes_of = {r["sample_id"]: int(r["n_boxes"]) for r in rows}
    groups = {int(r["group_id"]) for r in tv_rows}
    features_all = group_features(tv_rows, {r["sentinel_id"]: int(r["group_id"]) for r in tv_rows}, boxes_of)
    features = {g: features_all[g] for g in groups}

    fold_names = [f"fold{k}" for k in range(args.n_folds)]
    assign_of = assign_groups(features, {k: 1.0 / args.n_folds for k in fold_names}, args.seed)

    for k, name in enumerate(fold_names):
        fold_rows = []
        for row in tv_rows:
            r = dict(row)
            r["split"] = "val" if assign_of[int(row["group_id"])] == name else "train"
            fold_rows.append(r)
        fold_rows.extend(dict(r) for r in test_rows)
        fold_rows.sort(key=lambda r: r["sample_id"])
        write_csv(out / f"fold_{k}.csv", fold_rows, SPLIT_FIELDS)

    group_rows = []
    for g in sorted(features):
        f = features[g]
        group_rows.append(
            {
                "group_id": g,
                "fold": assign_of[g],
                "n_images": f["n_images"],
                "n_oil_images": f["n_oil_images"],
                "n_boxes": f["n_boxes"],
            }
        )
    write_csv(out / "groups.csv", group_rows, ["group_id", "fold", "n_images", "n_oil_images", "n_boxes"])
    write_json(
        out / "folds.json",
        {
            "n_folds": args.n_folds,
            "seed": args.seed,
            "radius_km": args.radius_km,
            "fold_of_group": {str(g): assign_of[g] for g in sorted(features)},
        },
    )

    check(rows, out, fold_names, args.n_folds)
    ready.write_text("ok\n")

    for k in range(args.n_folds):
        fold_rows = read_split_csv(out / f"fold_{k}.csv")
        print(f"fold {k}: " + summary_line([r for r in fold_rows if r["split"] != "test"]))
    print(summary_line(test_rows))
    print(f"wrote {out}/fold_0..{args.n_folds - 1}.csv, groups.csv, folds.json, READY")


def check(rows: list[dict], out: Path, fold_names: list[str], n_folds: int) -> None:
    """Structural self-check: one role per train_val sample, no group straddling, identical test rows."""
    base_test = sorted((r["sample_id"] for r in rows if r["split"] == "test"))
    tv_ids = sorted(r["sample_id"] for r in rows if r["split"] == "train_val")
    for k in range(n_folds):
        fold_rows = read_split_csv(out / f"fold_{k}.csv")
        roles: dict[str, str] = {}
        group_split: dict[str, str] = {}
        for r in fold_rows:
            if r["split"] == "test":
                continue
            if r["sample_id"] in roles:
                raise RuntimeError(f"fold_{k}.csv: sample {r['sample_id']} appears twice")
            roles[r["sample_id"]] = r["split"]
            if group_split.setdefault(r["group_id"], r["split"]) != r["split"]:
                raise RuntimeError(f"fold_{k}.csv: group {r['group_id']} straddles train and val")
        if sorted(roles) != tv_ids:
            raise RuntimeError(f"fold_{k}.csv: train/val sample set differs from train_val_test.csv")
        if sorted(r["sample_id"] for r in fold_rows if r["split"] == "test") != base_test:
            raise RuntimeError(f"fold_{k}.csv: test rows differ from train_val_test.csv")
        if not any(v == "val" for v in roles.values()) or not any(v == "train" for v in roles.values()):
            raise RuntimeError(f"fold_{k}.csv: empty train or val side")
        if len({v for v in roles.values()}) > 2 or not set(roles.values()) <= {"train", "val"}:
            raise RuntimeError(f"fold_{k}.csv: unexpected split values {set(roles.values())}")


if __name__ == "__main__":
    main()
