# Full-category results (primary final experiments)

Values below are reproduced exactly from the user-provided final values and match `FINAL_ALL_CATEGORY_SCORES.csv` in the final archive (percent units). Real3D-AD has 12 sources × 10 seeds; Anomaly-ShapeNet has 40 sources × seed 111 only. Anomaly-ShapeNet has no across-seed standard deviation.

| Dataset / metric | Paper | Our result |
|---|---:|---:|
| Real3D-AD object AUROC | 61.40 | 62.2838 ± 0.4452 |
| Real3D-AD object AP | 65.10 | 64.7243 ± 0.4707 |
| Real3D-AD object F1max | 71.30 | 71.3141 ± 0.1582 |
| Real3D-AD point AUROC | 84.50 | 81.1009 ± 0.4243 |
| Real3D-AD point AP | 17.00 | 14.6431 ± 0.3695 |
| Real3D-AD corrected standard AU-PRO | not directly comparable | 51.2514 ± 0.7014 |
| Anomaly-ShapeNet object AUROC | 65.20 | 65.6495 |
| Anomaly-ShapeNet object AP | 71.40 | 72.3717 |
| Anomaly-ShapeNet object F1max | 76.30 | 75.3704 |
| Anomaly-ShapeNet point AUROC | 87.30 | 80.2311 |
| Anomaly-ShapeNet point AP | 27.80 | 18.6380 |
| Anomaly-ShapeNet corrected standard AU-PRO | not directly comparable | 48.0241 |

The coverage manifest reports 120/120 and 40/40 source runs. The corrected standard AU-PRO must not be compared directly to legacy AU-PRO values in the paper. These results are observations, not claims of exact methodological replication.
