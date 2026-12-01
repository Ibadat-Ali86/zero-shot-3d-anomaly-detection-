# Project overview

**Back to Point: Exploring Point-Language Models for Zero-Shot 3D Anomaly Detection** is a research reproduction and audit project built around the released BTP code, a pretrained ULIP-2 point-language encoder, and Real3D-AD / Anomaly-ShapeNet. The local repository includes original implementation files, experiment tools, logs, result archives, and downloaded data/model artifacts.

The repository is a research archive, not a clean-room reimplementation. The full-category experiments are the primary final results; V6 three-source work is a separate supporting protocol. V10 is a prompt-fix candidate and is not treated as confirmed historical paper code.

## Evidence labels
- **Verified** means directly checked in source, machine metadata, an archive manifest, or a saved CSV.
- **Observed** means present in the current filesystem but not independently validated against an external source.
- **Interpretation** denotes an explanation of observed implementation behavior.
- **Unverified** means no local artifact currently supports a definitive statement.

## Current repository facts
- Local directory: `BTP-3DAD`; existing Git remote: `https://github.com/wistful-8029/BTP-3DAD.git` (the user also supplied a different target URL; see GitHub archive inventory).
- Existing branch at audit: `clean-main`, clean tracked source except modified tracked Python bytecode.
- Reproduction archive: `results/BTP_FYP_FINAL_REPRODUCTION_20261201_002607_463391`.
- Its coverage report records 120/120 Real3D-AD full-category source/seed runs and 40/40 Anomaly-ShapeNet source runs.
- Raw and processed datasets, pretrained weights, and checkpoints are local and excluded from ordinary Git tracking by policy and/or `.gitignore`.

## Documentation map
See the numbered files in this directory. The machine-readable registry is `experiment_registry.json`; full file-level metadata is `file_inventory.jsonl`.
