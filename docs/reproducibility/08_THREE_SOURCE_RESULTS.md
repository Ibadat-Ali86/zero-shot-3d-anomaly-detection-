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

Coverage audit found 60/60 evaluation completion markers. The result CSVs match the displayed means at the shown rounding. The training tree contains 50 regular checkpoint files plus 10 symlinked checkpoint directories; the V6 seed-111 Real3D car checkpoint resolves to the V3 seed-111 file. These metrics remain separate from the primary full-category tables.
