# Back to Point: Exploring Point-Language Models for Zero-Shot 3D Anomaly Detection

Research reproduction and audit archive for the BTP project. Baseline paper: [CVPR 2026](https://arxiv.org/abs/2603.21511). The project evaluates point-language features for zero-shot 3D anomaly detection using Real3D-AD and Anomaly-ShapeNet. This repository preserves the released implementation and local research artifacts; it is not a new implementation.

## Datasets and architecture
The workflow uses pretrained ULIP-2 / PointBERT point features, text representations, patch-level feature fusion, geometric features and anomaly scoring. Source modules include `models/ulip2_encoder.py`, `models/customized_network/`, `train.py`, and `test_standard_aupro.py`. Preprocessing uses unit-sphere normalization and farthest-point sampling into metadata-preserving NPZ files. Raw data and weights must be obtained from authorized sources and are not distributed here.

## Repository map
- `data/`, `pretrained/`, `downloads/`: local-only datasets, weights, downloads.
- `results/`, `outputs/`: experiment records, checkpoints, logs and evaluations (large files locally preserved).
- `btp_repro_tools/`: audit, evaluation, ablation and orchestration tools.
- `docs/reproducibility/`: research protocol, implementation audit, runbook, registry and archive inventory.

## Environment
The verified `btp-repro` environment on the audit machine used Python 3.10.22, PyTorch 2.1.0+cu121, CUDA 12.1 and RTX 4080. Activate with `conda activate btp-repro`; see [environment setup](docs/reproducibility/01_ENVIRONMENT_SETUP.md). Install native point-cloud extensions as appropriate for your local CUDA/PyTorch/compiler versions. Do not install the existing `requirements.txt` blindly: it includes machine-specific local package references.

## Dataset and run commands
See [dataset preparation](docs/reproducibility/02_DATASET_PREPARATION.md) and [runbook](docs/reproducibility/12_STEP_BY_STEP_RUNBOOK.md). Example preprocessing: `python utils/processing_real3d.py --raw_root /path/to/Real3D-AD-PCD --out_root ./data/Real3D-AD-2048-npz --num_samples 2048`. Example training and evaluation commands are in the runbook. Historical multi-seed jobs have distinct configurations and should use the scripts/configs in `btp_repro_tools/` and `results/`.

## Primary final full-category results
Real3D-AD: 12 source categories × 10 seeds (120 runs). Anomaly-ShapeNet: 40 source categories × one seed (111; 40 runs).

| Metric | Real3D-AD | Anomaly-ShapeNet |
|---|---:|---:|
| Object AUROC | 62.2838 ± 0.4452 | 65.6495 |
| Object AP | 64.7243 ± 0.4707 | 72.3717 |
| Object F1max | 71.3141 ± 0.1582 | 75.3704 |
| Point AUROC | 81.1009 ± 0.4243 | 80.2311 |
| Point AP | 14.6431 ± 0.3695 | 18.6380 |
| Corrected standard AU-PRO | 51.2514 ± 0.7014 | 48.0241 |

Only Real3D-AD has ten-seed variability; Anomaly-ShapeNet is a single-seed result. Corrected standard AU-PRO is not directly comparable with historical legacy AU-PRO. See [full results](docs/reproducibility/07_FULL_CATEGORY_RESULTS.md).

## Supporting V6 three-source experiment
V6 is a separate 3-source × 10-seed study (Real3D-AD: car/chicken/gemstone; Anomaly-ShapeNet: jar0/cup0/bowl5), not the primary full-category result. See [V6 results](docs/reproducibility/08_THREE_SOURCE_RESULTS.md).

## Limitations
The released training call path has an audited prompt-gradient discrepancy; historical evaluators use multiple scoring/AU-PRO formulas; full datasets, pretrained weights, and checkpoints are not all distributable through ordinary Git. This project does not claim exact reproduction of every paper-described mechanism. See [audit](docs/reproducibility/10_IMPLEMENTATION_AUDIT.md) and [limitations](docs/reproducibility/11_REPRODUCIBILITY_LIMITATIONS.md).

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

## Research documentation
Start with [project overview](docs/reproducibility/00_PROJECT_OVERVIEW.md), [experiment registry](docs/reproducibility/13_EXPERIMENT_REGISTRY.md), and [step-by-step runbook](docs/reproducibility/12_STEP_BY_STEP_RUNBOOK.md).
