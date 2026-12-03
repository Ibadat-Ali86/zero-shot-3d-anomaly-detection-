# Back to Point: Exploring Point-Language Models for Zero-Shot 3D Anomaly Detection

Research reproduction and audit archive for the BTP project. Baseline paper: [Back to Point (CVPR 2026)](https://arxiv.org/abs/2603.21511). The project studies point-language models for zero-shot 3D anomaly detection on Real3D-AD and Anomaly-ShapeNet. This repository preserves the released implementation and the accompanying research experiments; it is not a new implementation.

## Project and architecture

The implementation uses a pretrained ULIP-2 / PointBERT encoder, language representations, multi-layer point features, geometric feature processing, patch-level scoring, and global anomaly scoring. Source modules include `models/ulip2_encoder.py`, `models/customized_network/`, `train.py`, and `test_standard_aupro.py`. See the [source-based architecture notes](docs/reproducibility/04_MODEL_ARCHITECTURE.md) and [implementation audit](docs/reproducibility/10_IMPLEMENTATION_AUDIT.md) for important implementation caveats.

## Datasets

- **Real3D-AD:** 12 object categories. The primary final experiment trains on each source category with 10 seeds (111–120), evaluating the other 11 categories.
- **Anomaly-ShapeNet:** 40 object categories. The primary final experiment trains on each source category with seed 111, evaluating the other 39 categories.

Obtain datasets and ULIP-2 weights from their authorized sources. Raw datasets and pretrained weights are not distributed in this repository. Follow [dataset preparation](docs/reproducibility/02_DATASET_PREPARATION.md) and [preprocessing](docs/reproducibility/03_PREPROCESSING_PIPELINE.md) for the expected local layouts and 2,048-point preprocessing workflow.

## Environment and setup

The verified `btp-repro` environment used Python 3.10.22, PyTorch 2.1.0+cu121, CUDA 12.1, and an NVIDIA RTX 4080. See [environment setup](docs/reproducibility/01_ENVIRONMENT_SETUP.md). A starting environment file is provided at `environment/environment.yml`; native point-cloud/CUDA extensions may require host-specific installation steps. The original `requirements.txt` included machine-local package paths and is intentionally not included in the public archive.

```bash
conda env create -f environment/environment.yml
conda activate btp-repro
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
nvidia-smi
```

## Run the pipeline

See the [step-by-step runbook](docs/reproducibility/12_STEP_BY_STEP_RUNBOOK.md) for details and historical experiment commands. Example Real3D-AD preprocessing:

```bash
python utils/processing_real3d.py \
  --raw_root /path/to/Real3D-AD-PCD \
  --out_root ./data/Real3D-AD-2048-npz \
  --num_samples 2048
```

Example one-source training and standard AU-PRO evaluation:

```bash
python train.py \
  --train_class car \
  --train_split test \
  --data_root ./data/Real3D-AD-2048-npz \
  --model_path ./pretrained/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt \
  --output_root ./outputs/train

python test_standard_aupro.py \
  --ckpt_root ./outputs/train/Real3D/car/run_00_seed111/best.pth \
  --train_class car \
  --dataset_name Real3D \
  --data_root ./data/Real3D-AD-2048-npz \
  --model_path ./pretrained/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt \
  --output_dir ./outputs/eval/car_standard_aupro
```

## Primary final full-category results

Real3D-AD values are mean ± standard deviation over 10 seeds. Anomaly-ShapeNet uses one seed (111), so no across-seed standard deviation is available. Scores are percentages. The corrected standard AU-PRO values are not directly comparable to the paper's historical legacy AU-PRO.

| Metric | Paper: Real3D-AD | Our Real3D-AD (12 sources × 10 seeds) | Paper: Anomaly-ShapeNet | Our Anomaly-ShapeNet (40 sources × 1 seed) |
|---|---:|---:|---:|---:|
| Object AUROC | 61.40 | 62.2838 ± 0.4452 | 65.20 | 65.6495 |
| Object AP | 65.10 | 64.7243 ± 0.4707 | 71.40 | 72.3717 |
| Object F1max | 71.30 | 71.3141 ± 0.1582 | 76.30 | 75.3704 |
| Point AUROC | 84.50 | 81.1009 ± 0.4243 | 87.30 | 80.2311 |
| Point AP | 17.00 | 14.6431 ± 0.3695 | 27.80 | 18.6380 |
| Corrected standard AU-PRO | Not directly comparable | 51.2514 ± 0.7014 | Not directly comparable | 48.0241 |

The [final score CSV](results/BTP_FYP_FINAL_REPRODUCTION_20261201_002607_463391/reports/FINAL_ALL_CATEGORY_SCORES.csv) and [coverage verification](results/BTP_FYP_FINAL_REPRODUCTION_20261201_002607_463391/reports/coverage_verification.json) are the source records for the table. The archive verifies 120/120 Real3D-AD runs and 40/40 Anomaly-ShapeNet runs. The [full results notes](docs/reproducibility/07_FULL_CATEGORY_RESULTS.md) describe metric definitions and comparisons.

## Supporting V6 three-source results

V6 is a separate supporting protocol, not a full-category result: Real3D-AD sources are `car`, `chicken`, and `gemstone`; Anomaly-ShapeNet sources are `jar0`, `cup0`, and `bowl5`; each source uses seeds 111–120. Its 60/60 evaluation markers and summary CSVs are verified. See [V6 results](docs/reproducibility/08_THREE_SOURCE_RESULTS.md).

## Reproduction limitations

The released training path has an audited prompt-gradient discrepancy. The repository also contains distinct historical scoring and AU-PRO implementations, and the current source has an unresolved geometric supervision width mismatch against archived run evidence. These findings mean the results should not be described as an exact reproduction of every paper mechanism. See [limitations](docs/reproducibility/11_REPRODUCIBILITY_LIMITATIONS.md).

Large datasets, pretrained weights, checkpoints, and raw logs remain local because of redistribution, storage, or path-privacy constraints. The complete local file manifest is in [the archive inventory](docs/reproducibility/file_inventory.jsonl), and discovered result folders are indexed in the [experiment registry](docs/reproducibility/experiment_registry.json).

## Citation

```bibtex
@inproceedings{li2026back,
  title={Back to Point: Exploring Point-Language Models for Zero-Shot 3D Anomaly Detection},
  author={Li, Kaiqiang and Li, Gang and Zhou, Mingle and Li, Min and Han, Delong and Wan, Jin},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={14167--14177},
  year={2026}
}
```
