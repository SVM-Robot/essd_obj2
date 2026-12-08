"""Materialise the committed split CSVs into the Ultralytics dataset layout.

For every ``splits/folds/fold_k.csv`` this writes::

    datasets/essd/fold_k/
        images/{train,val,test}/<name>.jpg     symlink to the chip under --data-root
        labels/{train,val,test}/<name>.txt     ``cls cx cy w h`` per box, empty for no_oil
        essd_fold_k.yaml                       the dataset description Ultralytics reads

Ultralytics finds a label by swapping ``/images/`` for ``/labels/`` and the extension, so the
two trees mirror each other exactly and the stems match.  Coordinates are normalised to
``[0, 1]`` as YOLO requires; the chips keep their native size (Ultralytics letterboxes).

Usage::

    python -m src.prepare_dataset --data-root /cluster/projects/nn8106k/svm/data \\
        --out datasets/essd                       # all folds found in splits/folds
    python -m src.prepare_dataset --data-root ... --folds 0        # a single fold

``--copy`` hard-copies the chips instead of symlinking them.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from PIL import Image
from .data_handling.essd_common import read_split_csv, read_voc_boxes

SPLITS = ("train", "val", "test")
CLASS_INDEX = 0
CLASS_NAME = "oil"


def _stem(sample_id: str) -> str:
    """``oil/water/ow-0001.jpg`` -> ``oil_water_ow-0001`` (unique across the dataset)."""
    return Path(sample_id).with_suffix("").as_posix().replace("/", "_")


def _label_lines(boxes: list[tuple[float, float, float, float]], width: int, height: int) -> list[str]:
    """VOC pixel boxes -> Ultralytics ``cls cx cy w h`` lines, every value in ``[0, 1]``.

    Exact duplicate rows are dropped (the DARTIS XMLs double a few objects): Ultralytics removes
    exact duplicates itself while reading labels, so writing them only makes the files disagree
    with the instance counts `yolo val` reports.
    """
    lines: list[str] = []
    seen: set[str] = set()
    for x1, y1, x2, y2 in boxes:
        cx = min(max((x1 + x2) / 2 / width, 0.0), 1.0)
        cy = min(max((y1 + y2) / 2 / height, 0.0), 1.0)
        w = min(max((x2 - x1) / width, 0.0), 1.0)
        h = min(max((y2 - y1) / height, 0.0), 1.0)
        row = f"{CLASS_INDEX} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
        if row not in seen:  # dedup on the written values, exactly what Ultralytics compares
            seen.add(row)
            lines.append(row + "\n")
    return lines


def convert_fold(rows: list[dict], data_root: Path, fold_dir: Path, copy: bool = False) -> dict:
    """Write one fold's trees; returns ``{split: {"images": n, "boxes": n}}``."""
    for split in SPLITS:
        (fold_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (fold_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {split: {"images": 0, "boxes": 0} for split in SPLITS}
    for row in rows:
        split = row["split"]
        if split not in counts:
            raise ValueError(f"unexpected split {split!r} for {row['sample_id']}")
        source = data_root / row["image_path"]
        with Image.open(source) as image:
            width, height = image.size

        stem = _stem(row["sample_id"])
        target = fold_dir / "images" / split / f"{stem}.jpg"
        if not target.exists():
            if copy:
                shutil.copy2(source, target)
            else:
                target.symlink_to(source)

        boxes = read_voc_boxes(data_root / row["xml_path"] if row["xml_path"] else None)
        lines = _label_lines(boxes, width, height)
        (fold_dir / "labels" / split / f"{stem}.txt").write_text("".join(lines))

        counts[split]["images"] += 1
        counts[split]["boxes"] += len(lines)
    return counts


def write_yaml(path: Path, fold_dir: Path) -> None:
    """The ``data.yaml`` for one fold (absolute ``path``, so it works from any cwd)."""
    path.write_text(
        f"path: {fold_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"names: [{CLASS_NAME}]\n"
        "nc: 1\n"
    )


def check_fold(fold_dir: Path) -> None:
    """Fail loudly if the trees do not mirror each other - that is the swap YOLO relies on."""
    for split in SPLITS:
        images = sorted(p.stem for p in (fold_dir / "images" / split).glob("*.jpg"))
        labels = sorted(p.stem for p in (fold_dir / "labels" / split).glob("*.txt"))
        if images != labels:
            missing = sorted(set(images) - set(labels))
            raise RuntimeError(f"{split}: {len(missing)} image(s) without a label, e.g. {missing[:1]}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True, help="root the CSV image_path/xml_path are relative to")
    p.add_argument("--splits-dir", default="splits")
    p.add_argument("--out", default="datasets/essd", help="where the fold trees are written")
    p.add_argument("--folds", type=int, nargs="*", default=None, help="fold indices; default all found")
    p.add_argument("--copy", action="store_true", help="copy chips instead of symlinking")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    splits_dir = Path(args.splits_dir)
    out_dir = Path(args.out)

    if args.folds:
        folds = args.folds
    else:
        folds = sorted(int(p.stem.split("_")[1]) for p in (splits_dir / "folds").glob("fold_*.csv"))
    if not folds:
        raise SystemExit(f"no fold_*.csv under {splits_dir / 'folds'}")

    for k in folds:
        rows = read_split_csv(splits_dir / "folds" / f"fold_{k}.csv")
        if not rows:
            raise SystemExit(f"empty fold file for fold {k}")
        first = data_root / rows[0]["image_path"]
        if not first.exists():
            raise SystemExit(f"chip missing: {first} - is --data-root right?")

        fold_dir = out_dir / f"fold_{k}"
        counts = convert_fold(rows, data_root, fold_dir, copy=args.copy)
        yaml_path = fold_dir / f"essd_fold_{k}.yaml"
        write_yaml(yaml_path, fold_dir)
        check_fold(fold_dir)
        summary = "  ".join(f"{s}={counts[s]['images']}img/{counts[s]['boxes']}box" for s in SPLITS)
        print(f"fold {k}: {summary}\n          yaml {yaml_path}")


if __name__ == "__main__":
    main()
