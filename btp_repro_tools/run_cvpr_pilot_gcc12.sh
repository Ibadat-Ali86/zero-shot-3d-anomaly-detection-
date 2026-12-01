#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

BASE="$PWD/results/paper_claimed_cvpr2026_v3/pilot"
MODEL="$PWD/pretrained/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt"

[[ -s "$MODEL" ]] || {
  echo "STOP: pretrained model missing: $MODEL" >&2
  exit 1
}

[[ -f btp_repro_tools/test_cvpr2026_original.py ]] || {
  echo "STOP: evaluator missing" >&2
  exit 1
}

[[ ! -d "$BASE/train" && ! -d "$BASE/eval" ]] || {
  echo "STOP: pilot train/eval directory already exists" >&2
  exit 1
}

python -m py_compile \
  btp_repro_tools/preflight_cvpr.py \
  btp_repro_tools/test_cvpr2026_original.py

python - <<'PY'
import torch
assert torch.cuda.is_available(), "STOP: CUDA unavailable"
print("GPU:", torch.cuda.get_device_name(0))
PY

mkdir -p "$BASE/metadata" "$BASE/logs"

python -u btp_repro_tools/preflight_cvpr.py \
  | tee "$BASE/metadata/preflight.log"

sha256sum \
  train.py test.py data/anomaly_datasets.py \
  btp_repro_tools/test_cvpr2026_original.py \
  "$MODEL" > "$BASE/metadata/sha256.txt"

git rev-parse HEAD > "$BASE/metadata/git_commit.txt"
git status --short > "$BASE/metadata/git_status.txt"

for dataset in Real3D AnomalyShapeNet; do

  if [[ "$dataset" == Real3D ]]; then
    source=car
    root="$PWD/data/Real3D-AD-2048-clean-npz"
    expected=11
  else
    source=jar0
    root="$PWD/data/AnomalyShapeNet-2048-clean-npz"
    expected=39
  fi

  [[ -d "$root" ]] || {
    echo "STOP: missing $root" >&2
    exit 1
  }

  mapfile -t heldout < <(
    python - "$dataset" "$source" <<'PY'
import sys
from data.anomaly_datasets import PointCloudDataset
name, source = sys.argv[1:]
for cls in PointCloudDataset.PRESETS[name]:
    if cls != source:
        print(cls)
PY
  )

  [[ ${#heldout[@]} -eq "$expected" ]] || {
    echo "STOP: wrong held-out category count" >&2
    exit 1
  }

  run=run_00_seed111
  T="$BASE/train/$dataset/$source/$run"
  E="$BASE/eval/$dataset/$source/$run"

  echo "===== TRAIN $dataset | source=$source ====="

  python -u train.py \
    --dataset_name "$dataset" \
    --data_root "$root" \
    --model_path "$MODEL" \
    --output_root "$BASE/train" \
    --train_class "$source" \
    --train_split test \
    --run_idx 0 \
    --seed 111 \
    --epochs 100 \
    --num_points 2048 \
    --batch_size 2 \
    --n_ctx 4 \
    --global_alpha 0.5 \
    2>&1 | tee "$BASE/logs/${dataset}_train.log"

  [[ -s "$T/best.pth" && -s "$T/run_summary.json" ]] || {
    echo "STOP: training artifacts missing" >&2
    exit 1
  }

  echo "===== EVAL $dataset | held-out categories ====="

  mkdir -p "$E"

  python -u btp_repro_tools/test_cvpr2026_original.py \
    --dataset_name "$dataset" \
    --data_root "$root" \
    --model_path "$MODEL" \
    --ckpt_root "$T/best.pth" \
    --train_class "$source" \
    --classes "${heldout[@]}" \
    --output_dir "$E" \
    --num_points 2048 \
    --n_ctx 4 \
    --global_alpha 0.5 \
    --no-fullres_eval \
    2>&1 | tee "$BASE/logs/${dataset}_eval.log"

  python - "$E/test_per_class.csv" "$dataset" "$source" "$T/best.pth" <<'PY'
import csv, math, sys
from pathlib import Path
from data.anomaly_datasets import PointCloudDataset

path, ds, source, ckpt = sys.argv[1:]

with open(path, newline="") as f:
    rows = list(csv.DictReader(f))

classes = set(PointCloudDataset.PRESETS[ds])

assert len(rows) == len(classes)
assert {r["class"] for r in rows} == classes

keys = (
    "obj_AUROC", "obj_AP", "obj_F1max",
    "point_AUROC", "point_AP", "point_AUPRO"
)

for r in rows:
    assert r["train_class"] == source
    assert Path(r["checkpoint"]).resolve() == Path(ckpt).resolve()

    values = [float(r[k]) for k in keys]

    if r["class"] == source:
        assert all(math.isnan(v) for v in values), (
            "Training source was evaluated"
        )
    else:
        assert all(math.isfinite(v) for v in values), (
            f"Invalid result: {r['class']}"
        )

print(f"{ds}: held-out evaluation PASS")
PY

  touch "$E/.complete"

done

echo "BOTH DATASETS: PILOT COMPLETE"
