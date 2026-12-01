# V6 three-source results (supporting experiment)

V6 is separate from the primary full-category experiments. It uses three sources per dataset and seeds 111–120: Real3D-AD `car`, `chicken`, `gemstone`; Anomaly-ShapeNet `jar0`, `cup0`, `bowl5`. The stated protocol totals 60 evaluations across both datasets.

| Metric | Real3D-AD | Anomaly-ShapeNet |
|---|---:|---:|
| Object AUROC | 64.90% | 70.80% |
| Object AP | 67.05% | 76.82% |
| Object F1max | 72.67% | 77.82% |
| Point AUROC | 83.51% | 86.31% |
| Point AP | 16.53% | 26.36% |
| Legacy AU-PRO | 81.32% | 81.32% |

These supplied summary values are kept separate. Confirm their exact aggregation against the CSVs under `results/paper_claimed_cvpr2026_v6/three_source_10seed` before reuse.
