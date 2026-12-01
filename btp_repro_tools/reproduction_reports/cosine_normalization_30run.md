# BTP CVPR 2026 — Cosine Normalization Investigation

## Objective

Investigate why our object-level reproduction scores
differ from the original published CVPR 2026 results.

## Experiment

- Dataset 1: Anomaly-ShapeNet v2
- Dataset 2: Real3D-AD
- Training sources per dataset: 3
- Random seeds: 111–120
- Independent runs: 30 per dataset
- Evaluation: Held-out category macro averaging
- Checkpoints: Original trained baseline checkpoints
- Modification: Post-hoc cosine normalization only

No retraining or checkpoint modification was performed.

## Anomaly-ShapeNet Object Metrics

| Metric | CVPR | Original | Cosine Fusion |
|---|---:|---:|---:|
| AUROC | 65.20 | 70.7992 | 64.3304 |
| AP | 71.40 | 76.8190 | 70.5887 |
| F1max | 76.30 | 77.8152 | 75.5585 |

Training sources: bowl5, cup0, jar0.

Verified held-out category evaluations: 1170.
Reference metric mismatches: 0.

## Real3D-AD Object Metrics

| Metric | CVPR | Original | Cosine Fusion |
|---|---:|---:|---:|
| AUROC | 61.40 | 64.9009 | 61.4017 |
| AP | 65.10 | 67.0539 | 64.1202 |
| F1max | 71.30 | 72.6680 | 71.4607 |

Training sources: car, chicken, gemstone.

Verified held-out category evaluations: 330.
Reference metric mismatches: 0.

## Implementation Findings

The released implementation uses:
- L2-normalized global point-cloud features.
- L2-normalized text embeddings.
- Unnormalized learned patch embeddings.
- Raw dot-product differences for local scores.
- Temperature-scaled similarity for global scores.

On Anomaly-ShapeNet, our earlier diagnostic measured:
- Median local/global standard-deviation ratio: 81.31
- Median local/fused rank correlation: 0.999332

The original object-level predictions are dominated
by the maximum local patch score.

## Interpretation

Post-hoc cosine normalization shifts object-level
metrics substantially on both datasets.

The normalized results are closer to the published
CVPR values, but this does not demonstrate that
the authors used cosine normalization.

The normalization reduced detection performance
relative to our reproduced original implementation.

These results are diagnostic, not a new SOTA claim.

## Outstanding Questions

- Exact published training-source selection.
- Original evaluation and aggregation protocol.
- Whether the original experiments used a different
  feature normalization or score calibration.
- Effect of normalization when applied during training.

## Reproducibility Status

Original BTP source commit:
738f3ad51aaac71712e657b2ab0977dd5c3bcb65

60 runs validated against saved reference metrics.
No mismatches.

The separate 12-source Real3D-AD experiment requires
independent verification before final publication.
