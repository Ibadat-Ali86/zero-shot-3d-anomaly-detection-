# Model architecture (source-based)

The implementation composes a frozen pretrained ULIP-2/PointBERT encoder with trainable feature and scoring modules. `models/ulip2_encoder.py` wraps point and text encoding; `models/pointbert/` contains PointBERT-related encoder implementation and configs. The trained modules are constructed in `train.py::build_trainable_modules`.

```text
point cloud (sampled XYZ) ──> pretrained ULIP-2 / PointBERT ──> global feature + multi-layer point features
             │                                                     │
             ├─> patch neighborhoods ─> GFCM ─> geometric patch feature
             └─> patch neighborhoods ─> FPFH descriptor (Open3D)   │
                                      point/multilayer + FPFH + broadcast global feature
                                                       │
                                 MultiLayerFeatureEncoder / patch embeddings
                                                       │
             normal/anomalous text embeddings <── prompt learner + text encoder
                         │                             │
              global anomaly score          patch anomaly logits/probabilities
                         └── fusion / point-score reconstruction ──> object + point metrics
```

`GeometricFeatureCreationModule` (GFCM) aggregates neighborhood coordinate features through 1x1 convolutions, max pooling, and an MLP to a 33-D feature by default. `compute_patch_FPFH` assembles a supervision target by concatenating a 33-D FPFH vector, a 3-D normal, and four curvature statistics (40 values in the current source). The default `geo_dim` is 33 and the contrastive loss compares prediction and target feature widths, so the current source has an apparent 33-versus-40 width mismatch. Archived run logs show completed epochs; source/config provenance for those runs must be checked before attributing them to this exact checkout. This unresolved source-to-run consistency issue was not changed during archiving. `MultiLayerFeatureEncoder` projects the configured PointBERT layer features, GFCM features (passed through an argument named `fpfh_dim`), and broadcast global embedding to a common width and fuses them into patch embeddings. Exact tensor shapes and defaults are in the source.

Important implementation caveat: although `HybridPromptLearner.forward()` constructs embeddings containing its learnable context parameter and also returns token IDs, the training call path uses the token IDs; see the implementation audit. Do not infer that the paper-described prompt-learning mechanism is successfully optimized from module names alone.

Training losses in `loss.py` are binary focal, binary Dice, global binary cross-entropy (in `train.py`), and configurable FPFH supervision (`mse`, `cosine`, or contrastive). The CLI defaults and weighting are defined in `train.py::parse_args`.
