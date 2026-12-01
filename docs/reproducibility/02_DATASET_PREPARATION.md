# Dataset preparation

The code handles Real3D-AD and Anomaly-ShapeNet. Local raw and prepared variants exist under `data/`; these are large dataset artifacts and are not included in Git. Do not infer redistribution rights from their presence. Obtain datasets from their authorized project sources and put them in a local data directory.

`utils/processing_real3d.py` documents accepted raw layouts: class directories with `train`, `test`, and `gt` for Real3D-AD; Anomaly-ShapeNet uses `GT`. Its output `.npz` files include sampled points, point labels, original indices, normalized/original points, normalization metadata, source path, class, split, and anomaly flag. It uses unit-sphere normalization and farthest-point sampling (FPS).

Example command (adapt paths to authorized local dataset locations):
```bash
python utils/processing_real3d.py --raw_root /path/to/Real3D-AD-PCD --out_root ./data/Real3D-AD-2048-npz --num_samples 2048
```

Anomaly-ShapeNet processing is also routed through this utility; inspect `--help` for the current CLI options before running. No data preparation was run as part of this archival task.
