# ESSD/DARTIS 2019 oil-slick detector — official Ultralytics YOLO11n

Single-class, anchor-free detector for the DARTIS-2019 SAR chips, trained with the
**official Ultralytics stack**: no local model, loss, trainer or metric code. The data
pipeline (scene-grouped, leakage-free splits + VOC parser) is carried over unchanged and
committed under `splits/`.

Two steps: `extra/prepare_data.sh` turns the committed CSVs into the dataset layout
Ultralytics reads, then `j22.sh` trains and validates one YOLO11n per fold.

## Dataset

Chips live under `--data-root` (`/cluster/projects/nn8106k/svm/data` on the cluster) as
`essd_dartis/DARTIS_2019/{oil,no_oil}/{water,coast}/<name>.jpg`:

| | |
|---|---|
| images | 3655 total: 1365 `oil`, 2290 `no_oil` |
| image | 8-bit grayscale (VV), square; 640x640 for 3581, ~70 larger |
| labels | Pascal-VOC `.xml` beside each `oil` image, 3225 `<object>` boxes, all `name=oil` |
| boxes | tiny: median ~36x39 px (~0.35 % of the image area) |
| scenes | 1181 unique `sentinel_id` acquisitions; 314 scenes contain both classes |

`no_oil` images have no XML and are pure background (empty targets).

## Splits and folds — scene-grouped, leakage-free

Chips from one Sentinel-1 acquisition overlap, so splitting per image leaks. Scenes whose
patch centres lie within `--radius-km` (default 13 km) are merged into a site group
(union-find over scene centres) and whole groups are assigned by a greedy largest-first fill
that balances image count and box mass; the 3655 images collapse to 342 groups. Everything is
committed (~4 MB):

* `splits/train_val_test.csv` — 3655 rows, `split` in {`train_val`, `test`}; 548 test images (15 %).
* `splits/folds/fold_0..4.csv` — one file per fold, `split` in {`train`, `val`, `test`}; the
  `test` rows are byte-identical across the five files and no group mixes `train` and `val`.
* `splits/site_groups.csv`, `splits/summary.json` — per-group and per-split counts, `leak_free`.

Regeneration is the same two commands as before (it needs a `manifest.csv` under the data
root, which is currently missing on the cluster — treat the committed CSVs as the source of
truth):

```
python -m src.data_handling.split_dataset --data-root "$DATA" --out splits
python -m src.data_handling.make_folds    --data-root "$DATA" --splits-dir splits --out splits/folds
```

**Fold imbalance is a property of this dataset, not a bug.** One 295-image group carries 644
boxes (23 % of the train_val box mass), so whichever fold holds it has a much smaller `val`
side (fold 1: 295 images / 644 boxes vs ~703 / ~510 elsewhere). Both classes are present in
every train and val side.

## Step 1 — build the YOLO dataset (once, CPU, ~1 min)

```
cd /cluster/projects/nn8106k/svm/obj_det_2
sbatch extra/prepare_data.sh          # or: bash extra/prepare_data.sh
```

That is a thin wrapper; the work is done by `src/prepare_dataset.py`, which writes per fold:

```
datasets/essd/fold_0/
  images/{train,val,test}/<name>.jpg   symlink into $DATA (use --copy for real copies)
  labels/{train,val,test}/<name>.txt   one line per box: `0 cx cy w h`, normalised to [0, 1]
  essd_fold_0.yaml                     path / train / val / test / names: [oil] / nc: 1
```

* `no_oil` chips get an **empty** `.txt` — that is how YOLO sees a background image.
* Chips are neither resized nor rewritten; Ultralytics letterboxes to `imgsz` itself, so no
  box has to be touched by hand.
* The label files mirror the image tree because Ultralytics resolves a label by swapping
  `/images/` for `/labels/` and the extension; the script refuses to finish if they differ.
* Boxes are normalised from the VOC pixels (`--data-root` + `image_path`/`xml_path` come from
  the committed split CSV), so `labels/.../*.txt` can be sanity-checked against the XML by hand.
* The DARTIS XMLs double a few objects. The converter drops exact duplicate rows, exactly as
  Ultralytics does while reading labels, so the label files, the `boxes=` summary and the
  instance counts in `yolo val` agree with each other (476 instances for the 483 test boxes).

## Step 2 — train and evaluate (GPU, one job per fold)

```
sbatch /cluster/home/svmaddon/scripts/j22.sh        # baseline: from scratch, imgsz 1024
sbatch /cluster/home/svmaddon/scripts/j22_pre.sh    # the same + COCO-pretrained weights
```

Both run array 0-4: each job trains on the `fold_$K` tree built from `splits/folds/fold_$K.csv`.
Training validates on that fold's **val** split every epoch — that is the selection metric
(`<TAG>/fold_$K/results.csv`, `<TAG>/fold_$K/results.png`). The shared 548-image **test** split is
scored only when you ask for it (`EVAL_TEST=1`), so it stays a held-out report instead of slowly
becoming a second validation set. Logs:
`/cluster/home/svmaddon/scripts/logs/{outs,errs}/essd2_fold*.out`.

| knob | default | why |
|---|---|---|
| `IMGSZ` | 1024 | a median 36 px target becomes ~58 px. A bigger `imgsz` does **not** drop samples — every chip is still seen once per epoch — it only costs compute and memory |
| `EPOCHS` / `PATIENCE` | 100 / 20 | val curves peak near epoch 60 and the tail only overfits, so stop early |
| `CACHE` | `ram` | every chip is decoded once (~2.5 GB at 1024) instead of every epoch |
| `WORKERS` | 4 | 2 loaders x 4 = 8 = `--cpus-per-task`, no oversubscription |
| `AMP` | `False` | keeps the ablations numerically identical (and the AMP check wants `yolo11n.pt`) |
| `EVAL_TEST` | `0` | test is **not** scored by default; `EVAL_TEST=1` scores it once and writes `test_metrics.json` (`mAP50`, `mAP50-95`, P/R at max-F1, F1, instance counts, speed) next to the plots |
| augmentation | off | mosaic/scale/rotate would shrink 36 px boxes below a stride; only hflip is kept |

`TAG`/`MODEL`/`IMGSZ`/`EPOCHS`/`BATCH`/… are environment overrides, so any variant runs without
editing a file, and every ablation writes its own root instead of overwriting an earlier result:

```
sbatch --export=ALL,TAG=i1280,IMGSZ=1280 /cluster/home/svmaddon/scripts/j22.sh
```

```
$RUNS = /cluster/projects/nn8106k/svm/runs/obj_det_2
  <TAG>/fold_$K/weights/best.pt   the checkpoint (best fitness = 0.1*mAP50 + 0.9*mAP50-95)
  <TAG>/fold_$K/results.csv       per-epoch losses and metrics - the training curves
  <TAG>/fold_$K/results.png       the same, plotted, plus PR / F1 / P / R and confusion plots
  <TAG>/fold_${K}_test/           test-split plots + test_metrics.json (written only with EVAL_TEST=1)
  fold_$K/                        the earlier 640 px from-scratch baseline, kept for reference
```

Local equivalent (any machine with `ultralytics` installed):

```
yolo detect train model=yolo11n.yaml data=datasets/essd/fold_0/essd_fold_0.yaml \
    imgsz=1024 epochs=100 patience=20 batch=8 device=0 cache=ram \
    mosaic=0.0 scale=0.0 translate=0.0 degrees=0.0 shear=0.0 perspective=0.0 \
    flipud=0.0 fliplr=0.5 hsv_h=0.0 hsv_s=0.0 hsv_v=0.0
yolo detect val model=runs/detect/train/weights/best.pt \
    data=datasets/essd/fold_0/essd_fold_0.yaml split=test imgsz=1024
```

## Metrics

`yolo detect val` reports per split:

| key | meaning |
|---|---|
| `metrics/mAP50(B)` | AP at IoU 0.50 |
| `metrics/mAP50-95(B)` | AP averaged over IoU 0.50:0.05:0.95 — the headline number |
| `metrics/precision(B)`, `metrics/recall(B)` | precision / recall **at the max-F1 confidence** |

The best-F1 of the previous version is therefore still recoverable: `F1 = 2PR/(P+R)` from the
printed P and R. Ultralytics decodes with its own NMS at `conf=0.001, iou=0.7, max_det=300`;
pass explicit values to `val` to score a different operating point.

## Inspecting predictions

After a fold has trained, `src/inspect_predictions.ipynb` draws ground truth (green) and
predictions (red, with the score) on a handful of `test` chips. `TAG`/`FOLD` pick the run
(`$RUNS/$TAG/fold_K/weights/best.pt`) and the matching `splits/folds/fold_K.csv`; the chips are
letterboxed to the `imgsz` read back from that run's `args.yaml`. Its last cell scores exactly the
drawn chips with Ultralytics' own validator — a `val:` text file is an image list — so those
numbers come from the same NMS/AP code as `yolo val` (it needs the step-1 tree under
`datasets/essd`).

## Augmentation

Deliberately off in `j22.sh`. Ultralytics' default mosaic/scale/rotate would shrink the ~36 px
targets below one feature stride. Only horizontal flip is kept, which is exact for square
chips (`degrees=0, translate=0, shear=0, perspective=0, flipud=0, hsv_*=0`). Re-enable mosaic
or scale only if you accept that the boxes become smaller than the stride.

## Pretrained weights

`j22_pre.sh` is the pretrained ablation: identical to `j22.sh`, only `MODEL` differs
(`$PROJECT/weights/yolo11n.pt`, `TAG=i1024pre`). Download the weights **once on a node with
internet** (compute nodes are offline):

```
cd /cluster/projects/nn8106k/svm/obj_det_2 && mkdir -p weights
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"    # drops yolo11n.pt in the cwd
mv yolo11n.pt weights/
```

Nothing else changes: the chips are grayscale JPEGs and Ultralytics reads them as 3-channel BGR by
replication, so 3-channel COCO weights apply without touching the dataset. (`single_cls` is not
needed — the dataset already has `nc: 1`.) With a local `yolo11n.pt` present you may also set
`AMP=True`; the AMP check looks for that file and would otherwise try to download it.

## Layout

```
src/prepare_dataset.py               split CSV + VOC XML -> Ultralytics trees + data.yaml
src/data_handling/essd_common.py     manifest/VOC parsing, site_groups, assign_groups
src/data_handling/split_dataset.py   train_val / test CLI (+ .ipynb)
src/data_handling/make_folds.py      5-fold CLI            (+ .ipynb)
src/inspect_predictions.ipynb        draws GT vs predicted boxes on test samples
splits/                              committed, leakage-free split and fold CSVs
tests/test_splits.py                 leakage / structure invariants of the splits
tests/test_prepare_dataset.py        label normalisation and mirrored trees
extra/prepare_data.sh                Step 1: build datasets/essd (Slurm CPU wrapper)
datasets/, runs/                     generated (git-ignored)
```

Cluster job: `/cluster/home/svmaddon/scripts/j22.sh` — self-contained, paths at the top of the
file. The venv (`/cluster/projects/nn8106k/svm/venv-lite`) must have `ultralytics` installed
(do it on the login node, interactively).
