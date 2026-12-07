#!/bin/bash
#SBATCH --job-name=essd2_data
#SBATCH --account=NN8106K
#SBATCH --time=00:30:00
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --output=/cluster/home/svmaddon/scripts/logs/outs/%x-%j.out
#SBATCH --error=/cluster/home/svmaddon/scripts/logs/errs/%x-%j.err

# Preliminary step for obj_det_2: turn the committed split CSVs into the dataset layout
# Ultralytics reads - per fold, symlinked chips + one label .txt per chip + a data.yaml.
# It provisions symlinks, so it is cheap and safe to re-run; existing chips are left alone.
#
#   sbatch extra/prepare_data.sh                 (Slurm, CPU, ~1 min)
#   bash   extra/prepare_data.sh                 (same, straight on the login node)
#   bash   extra/prepare_data.sh --folds 0 --copy (one fold, real copies)
#
# The training job (scripts/j22.sh) refuses to start until these yaml files exist.

set -euo pipefail

PROJECT=/cluster/projects/nn8106k/svm/obj_det_2
DATA=/cluster/projects/nn8106k/svm/data
VENV=/cluster/projects/nn8106k/svm/venv-lite
OUT=$PROJECT/datasets/essd

module --quiet reset 2>/dev/null || true
module load Python/3.12.3-GCCcore-13.3.0 2>/dev/null || true
source "$VENV/bin/activate"

cd "$PROJECT"
python -m src.prepare_dataset --data-root "$DATA" --splits-dir "$PROJECT/splits" --out "$OUT" "$@"
