# Step-by-step runbook

## 1. Environment
```bash
conda activate btp-repro
python --version
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")'
nvidia-smi
```

## 2. Data preparation
Use authorized local dataset copies; see `02_DATASET_PREPARATION.md`. Inspect the current CLI before execution: `python utils/processing_real3d.py --help`. A documented Real3D-AD example is:
```bash
python utils/processing_real3d.py --raw_root /path/to/Real3D-AD-PCD --out_root ./data/Real3D-AD-2048-npz --num_samples 2048
```

## 3. One-source training/evaluation (example based on root README)
```bash
python train.py --train_class car --train_split test --data_root ./data/Real3D-AD-2048-npz --model_path ./pretrained/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt --output_root ./outputs/train
python test_standard_aupro.py --ckpt_root ./outputs/train/Real3D/car/run_00_seed111/best.pth --train_class car --dataset_name Real3D --data_root ./data/Real3D-AD-2048-npz --model_path ./pretrained/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt --output_dir ./outputs/eval/car_standard_aupro
```

## 4. Historical batches and aggregation
Use the archived shell/Python orchestrators under `btp_repro_tools/` for the exact historical variations. Inspect their source and destination paths before invoking; many scripts are configured for substantial GPU work and write into `results/`. `btp_repro_tools/aggregate_results.py` is an available aggregation utility. Do not rerun training simply to validate this archive.

## 5. Audit and integrity
Review `experiment_registry.json`, `file_inventory.jsonl`, `results/BTP_FYP_FINAL_REPRODUCTION_20261201_002607_463391/reports/coverage_verification.json`, and `reports/SHA256_BACKUP_MANIFEST.csv`.
