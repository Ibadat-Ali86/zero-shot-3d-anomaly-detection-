# Checkpoint provenance

The expected digests were matched against local checkpoint files using the full-file inventory.

| Checkpoint group | SHA-256 | Verified location(s) |
|---|---|---|
| V3 seed-111 | `26b8d426b0ca1ba3dd0b0c76607061bc674c6368ed03284ec29d5346b78e6956` | `results/paper_claimed_cvpr2026_v3/pilot/train/Real3D/car/run_00_seed111/best.pth` |
| V4 seed-111 | `45c086fcd2cefac98d5f5e205145f44c2ccde4d088a5cc5b7812e6858bc9e696` | V4 full run, exhaustive V4 archive, and final archive external reference |
| V6 seed-111 | same as V3 | V6 seed-111 `Real3D/car` run is a symlink to the V3 path above |
| cosine seed-111 | `87f578fbefca3b7f8a2b99d0e5a5a1dcf38ba22f893aebb9a82c91f036094227` | `results/cosine_training_ablation/train/Real3D/car/run_00_seed111/best.pth` |

Thus V3 and V6 seed-111 resolve to byte-identical checkpoint content; V4 and cosine are separate checkpoint contents. The archive audit reports prompt learner tensors identical in the audited V3, V4, and cosine comparisons while other model tensors differed. This tensor-level comparison is an archived audit finding; the source-level hash verification above does not by itself prove tensor-level state. Full file hashes appear in `file_inventory.jsonl`.
