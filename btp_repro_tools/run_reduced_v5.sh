#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

BASE="$PWD/results/paper_claimed_cvpr2026_v5/released_script_seed111"
OLD="$PWD/results/paper_claimed_cvpr2026_v3/pilot"
MODEL="$PWD/pretrained/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt"
EVALUATOR="$PWD/btp_repro_tools/test_cvpr2026_original.py"

echo "===== VERIFY REUSABLE PILOT ====="
[[ -f "$OLD/metadata/sha256.txt" ]] || exit 1
sha256sum -c "$OLD/metadata/sha256.txt"

for spec in "Real3D car" "AnomalyShapeNet jar0"; do
  read -r ds src <<< "$spec"
  R="$ds/$src/run_00_seed111"

  [[ -s "$OLD/train/$R/best.pth" ]] || exit 1
  [[ -s "$OLD/train/$R/run_summary.json" ]] || exit 1
  [[ -f "$OLD/eval/$R/.complete" ]] || exit 1
  [[ -s "$OLD/eval/$R/test_per_class.csv" ]] || exit 1
done

mkdir -p "$BASE"/{train,eval,logs,metadata,reports}

{
  echo "Protocol: reduced CVPR historical scoring"
  echo "Seed: 111"
  echo "Epochs: 100"
  echo "Points: 2048"
  echo "Prompt context: 4"
  echo "Batch size: 2"
  echo "Global alpha: 0.5"
  echo "Training split: test, auxiliary source only"
  echo "Evaluation: held-out categories only"
  echo "Full-resolution evaluation: disabled"
  echo "Point PRO: historical coverage metric, not standard AU-PRO"
  sha256sum train.py loss.py data/anomaly_datasets.py \
    btp_repro_tools/audit_reduced_v5.py \
    btp_repro_tools/run_reduced_v5.sh \
    "$EVALUATOR" "$MODEL"
} > "$BASE/metadata/protocol.current"

if [[ -f "$BASE/metadata/protocol.txt" ]]; then
  cmp -s "$BASE/metadata/protocol.current" \
         "$BASE/metadata/protocol.txt" || {
    echo "STOP: Protocol changed" >&2
    exit 1
  }
  rm "$BASE/metadata/protocol.current"
else
  mv "$BASE/metadata/protocol.current" \
     "$BASE/metadata/protocol.txt"
fi

echo "===== DATA PREFLIGHT ====="
python -u btp_repro_tools/audit_reduced_v5.py
python -u btp_repro_tools/preflight_cvpr.py \
  | tee "$BASE/metadata/preflight.log"

for spec in \
  "Real3D chicken" \
  "Real3D gemstone" \
  "AnomalyShapeNet cup0" \
  "AnomalyShapeNet bowl5"
do
  read -r ds src <<< "$spec"

  if [[ "$ds" == Real3D ]]; then
    ROOT="$PWD/data/Real3D-AD-2048-clean-npz"
  else
    ROOT="$PWD/data/AnomalyShapeNet-2048-clean-npz"
  fi

  RUN="run_00_seed111"
  R="$ds/$src/$RUN"
  T="$BASE/train/$R"
  E="$BASE/eval/$R"

  mapfile -t HELDOUT < <(
    python - "$ds" "$src" <<'PY'
import sys
from data.anomaly_datasets import PointCloudDataset
ds, source = sys.argv[1:]
assert source in PointCloudDataset.PRESETS[ds]
for name in PointCloudDataset.PRESETS[ds]:
    if name != source:
        print(name)
PY
  )

  expected=11
  [[ "$ds" == AnomalyShapeNet ]] && expected=39
  [[ "${#HELDOUT[@]}" -eq "$expected" ]] || exit 1

  echo "===== $ds | TRAIN SOURCE: $src ====="

  if [[ ! -e "$T" ]]; then
    python -u train.py \
      --dataset_name "$ds" \
      --data_root "$ROOT" \
      --model_path "$MODEL" \
      --output_root "$BASE/train" \
      --train_class "$src" \
      --train_split test \
      --run_idx 0 \
      --seed 111 \
      --epochs 100 \
      --num_points 2048 \
      --batch_size 2 \
      --n_ctx 4 \
      --global_alpha 0.5 \
      --device cuda \
      > "$BASE/logs/${ds}_${src}_train.log" 2>&1
  fi

  [[ -s "$T/best.pth" ]] || {
    echo "STOP: Missing or incomplete checkpoint: $T"
    exit 1
  }
  [[ -s "$T/run_summary.json" ]] || exit 1

  echo "===== $ds | EVALUATE HELD-OUT CATEGORIES ====="

  if [[ ! -e "$E" ]]; then
    mkdir -p "$E"

    python -u "$EVALUATOR" \
      --dataset_name "$ds" \
      --data_root "$ROOT" \
      --model_path "$MODEL" \
      --ckpt_root "$T/best.pth" \
      --train_class "$src" \
      --classes "${HELDOUT[@]}" \
      --output_dir "$E" \
      --num_points 2048 \
      --n_ctx 4 \
      --global_alpha 0.5 \
      --no-fullres_eval \
      --device cuda \
      > "$BASE/logs/${ds}_${src}_eval.log" 2>&1
  fi

  [[ -s "$E/test_per_class.csv" ]] || exit 1

  python - "$E/test_per_class.csv" "$ds" "$src" <<'PY'
import csv, math, sys
from data.anomaly_datasets import PointCloudDataset

path, ds, source = sys.argv[1:]
with open(path, newline="") as f:
    rows = list(csv.DictReader(f))

classes = set(PointCloudDataset.PRESETS[ds])
assert len(rows) == len(classes)
assert {r["class"] for r in rows} == classes
assert all(r["train_class"] == source for r in rows)

metrics = ("obj_AUROC", "obj_AP", "obj_F1max",
           "point_AUROC", "point_AP", "point_AUPRO")

for row in rows:
    values = [float(row[k]) for k in metrics]
    if row["class"] == source:
        assert all(math.isnan(v) for v in values)
    else:
        assert all(math.isfinite(v) for v in values)

print(ds, source, "VALIDATION PASS")
PY

  touch "$E/.complete"
  echo "$ds $src: COMPLETE"
done

echo "FOUR NEW RUNS COMPLETE"
