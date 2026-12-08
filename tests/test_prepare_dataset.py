"""The CSV+XML -> Ultralytics layout conversion: normalised labels and mirrored trees."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.prepare_dataset import check_fold, convert_fold, write_yaml  # noqa: E402

XML = """<annotation>
 <size><width>{w}</width><height>{h}</height><depth>1</depth></size>
 {objects}
</annotation>
"""
OBJECT = """<object><name>oil</name><bndbox>
 <xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax>
</bndbox></object>"""


def _write_image(path: Path, size: tuple[int, int], value: int = 128) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, value).save(path)


def _fixture(tmp_path: Path):
    """One oil chip with one box, one non-square no_oil chip (a background sample)."""
    root = tmp_path / "data"
    _write_image(root / "oil" / "water" / "ow-0001.jpg", (640, 640))
    _write_image(root / "no_oil" / "coast" / "nc-0001.jpg", (640, 320))
    (root / "oil" / "water" / "ow-0001.xml").write_text(
        XML.format(w=640, h=640, objects=OBJECT.format(x1=300, y1=300, x2=340, y2=320))
    )
    rows = [
        {
            "sample_id": "oil/water/ow-0001.jpg",
            "image_path": "oil/water/ow-0001.jpg",
            "xml_path": "oil/water/ow-0001.xml",
            "split": "train",
        },
        {
            "sample_id": "no_oil/coast/nc-0001.jpg",
            "image_path": "no_oil/coast/nc-0001.jpg",
            "xml_path": "",
            "split": "val",
        },
    ]
    return rows, root


def test_labels_are_normalised_and_backgrounds_get_an_empty_file(tmp_path):
    rows, root = _fixture(tmp_path)
    out = tmp_path / "out"
    counts = convert_fold(rows, root, out)

    assert counts["train"] == {"images": 1, "boxes": 1}
    assert counts["val"] == {"images": 1, "boxes": 0}

    cls, cx, cy, w, h = (out / "labels" / "train" / "oil_water_ow-0001.txt").read_text().split()
    assert cls == "0"
    assert (float(cx), float(cy)) == pytest.approx((320 / 640, 310 / 640))
    assert (float(w), float(h)) == pytest.approx((40 / 640, 20 / 640))

    # a no_oil chip still gets its (empty) label file - that is the background sample
    assert (out / "labels" / "val" / "no_oil_coast_nc-0001.txt").read_text() == ""
    assert (out / "images" / "train" / "oil_water_ow-0001.jpg").exists()
    check_fold(out)


def test_box_stays_in_the_unit_square_when_the_xml_exceeds_the_chip(tmp_path):
    rows, root = _fixture(tmp_path)
    (root / "oil" / "water" / "ow-0001.xml").write_text(
        XML.format(w=640, h=640, objects=OBJECT.format(x1=300, y1=300, x2=700, y2=700))
    )
    out = tmp_path / "out"
    convert_fold(rows, root, out)
    values = [float(v) for v in (out / "labels" / "train" / "oil_water_ow-0001.txt").read_text().split()[1:]]
    assert all(0.0 <= v <= 1.0 for v in values)


def test_yaml_describes_the_tree(tmp_path):
    rows, root = _fixture(tmp_path)
    out = tmp_path / "out"
    convert_fold(rows, root, out)
    yaml_path = out / "essd_fold_0.yaml"
    write_yaml(yaml_path, out)

    text = yaml_path.read_text()
    assert f"path: {out.resolve()}" in text
    for key in ("train: images/train", "val: images/val", "test: images/test", "names: [oil]", "nc: 1"):
        assert key in text


def test_exact_duplicate_boxes_are_written_once(tmp_path):
    """The DARTIS XMLs double a few objects; Ultralytics removes exact duplicates, so we do too."""
    rows, root = _fixture(tmp_path)
    box = OBJECT.format(x1=300, y1=300, x2=340, y2=320)
    (root / "oil" / "water" / "ow-0001.xml").write_text(XML.format(w=640, h=640, objects=box + box))
    out = tmp_path / "out"
    counts = convert_fold(rows, root, out)

    assert counts["train"] == {"images": 1, "boxes": 1}  # the doubled object counts once
    assert len((out / "labels" / "train" / "oil_water_ow-0001.txt").read_text().splitlines()) == 1
