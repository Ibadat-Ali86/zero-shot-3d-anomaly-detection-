#!/usr/bin/env bash
set -Eeuo pipefail
cd "$HOME/research/BTP-3DAD"

SEED=111
TRAIN_ROOT="$PWD/outputs/repro_one_vs_rest"
BASE="$PWD/outputs/btp_benchmark_v1"
MODEL="$PWD/pretrained/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt"

[[ -s "$MODEL" && -s pretrained/open_clip_pytorch_model.bin ]] || {
  echo "ERROR: Missing pretrained models"
  exit 1
}

mkdir -p "$BASE/logs" "$BASE/eval" "$BASE/reports"

run_dataset() {
  local ds="$1" data expected src run ckpt ev log
  local -a sources

  if [[ "$ds" == AnomalyShapeNet ]]; then
    data="$PWD/data/AnomalyShapeNet-2048-clean-npz"
    expected=40
    sources=(jar0 cup0 bowl5)
  else
    data="$PWD/data/Real3D-AD-2048-clean-npz"
    expected=12
    sources=(car chicken gemstone)

    if [[ ! -d "$data" ]]; then
      echo "Preprocessing Real3D-AD..."

      [[ -d data/real3d_extracted/Real3D-AD-PCD ]] || {
        echo "ERROR: Real3D raw dataset missing"
        exit 1
      }

      python -u utils/processing_real3d.py \
        --raw_root ./data/real3d_extracted/Real3D-AD-PCD \
        --out_root "$data" \
        --dataset real3d \
        --num_samples 2048 \
        --seed 0 \
        --device cuda \
        --output_format npz \
        2>&1 | tee "$BASE/logs/Real3D_preprocess.log"
    fi
  fi

  python - "$data" "$expected" "${sources[@]}" <<'PY'
import sys
from pathlib import Path

root, expected, *sources = sys.argv[1:]
root = Path(root)
expected = int(expected)

classes = [
    p.name for p in root.iterdir()
    if p.is_dir() and list((p / "test").glob("*.npz"))
]

assert len(classes) == expected, (
    f"Expected {expected} classes, found {len(classes)}"
)

assert all(x in classes for x in sources), (
    "Missing source training categories"
)

print(f"DATASET CHECK: PASS ({len(classes)} classes)")
PY

  for src in "${sources[@]}"; do
    run="$TRAIN_ROOT/$ds/$src/run_00_seed${SEED}"
    ckpt="$run/best.pth"
    ev="$BASE/eval/$ds/$src/run_00_seed${SEED}"
    log="$BASE/logs/$ds"

    mkdir -p "$log"

    if [[ -s "$ckpt" && -s "$run/run_summary.json" && -s "$run/config.json" ]]; then

      python - "$run/config.json" "$ds" "$src" <<'PY'
import sys, json

c = json.load(open(sys.argv[1]))
ds, src = sys.argv[2:]

expected = {
    "dataset_name": ds,
    "class": src,
    "epochs": 100,
    "seed": 111,
    "batch_size": 2,
    "num_points": 2048,
    "train_split": "test"
}

for key, value in expected.items():
    assert c.get(key) == value, (
        f"Checkpoint configuration mismatch: {key}"
    )

print("EXISTING CHECKPOINT: VERIFIED")
PY

    else
      [[ ! -e "$ckpt" ]] || {
        echo "ERROR: Incomplete checkpoint: $ckpt"
        exit 1
      }

      echo "TRAINING: $ds / $src"

      python -u train.py \
        --dataset_name "$ds" \
        --train_class "$src" \
        --train_split test \
        --data_root "$data" \
        --model_path "$MODEL" \
        --epochs 100 \
        --batch_size 2 \
        --num_points 2048 \
        --num_workers 4 \
        --seed "$SEED" \
        --run_idx 0 \
        --output_root "$TRAIN_ROOT" \
        2>&1 | tee "$log/${src}_train.log"
    fi

    [[ -s "$ckpt" && -s "$run/run_summary.json" ]] || {
      echo "ERROR: Training checkpoint missing"
      exit 1
    }

    if [[ -e "$ev/.DONE" && -s "$ev/test_per_class.csv" ]]; then
      echo "EVALUATION REUSED: $ds / $src"
    else
      if [[ -d "$ev" ]]; then
        mv "$ev" "${ev}.partial.$(date +%Y%m%d_%H%M%S)_$$"
      fi

      mkdir -p "$ev"

      echo "EVALUATING: $ds / $src"

      python -u test_standard_aupro.py \
        --ckpt_root "$ckpt" \
        --train_class "$src" \
        --dataset_name "$ds" \
        --data_root "$data" \
        --model_path "$MODEL" \
        --global_alpha 0.5 \
        --topk_ratio 0.2 \
        --fullres_eval \
        --output_dir "$ev" \
        2>&1 | tee "$log/${src}_eval.log"

      python btp_repro_tools/aggregate_results.py \
        check "$ds" "$src" "$ev/test_per_class.csv" "$data"

      touch "$ev/.DONE"
    fi
  done

  python btp_repro_tools/aggregate_results.py \
    export "$ds" "$data" "$BASE/eval" "$BASE/reports"
}

case "${1:-all}" in
  anomaly) run_dataset AnomalyShapeNet ;;
  real3d) run_dataset Real3D ;;
  all)
    run_dataset AnomalyShapeNet
    run_dataset Real3D
    ;;
  *)
    echo "Usage: run_benchmark.sh [all|anomaly|real3d]"
    exit 2
    ;;
esac
