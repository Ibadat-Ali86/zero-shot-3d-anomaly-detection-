# Training methodology

`train.py` orchestrates one-vs-rest training by source category and seed. It creates the ULIP-2 encoder, patch feature embedder, geometric encoder, and prompt learner, then optimizes the trainable modules. The default objective combines point focal loss, point Dice loss, weighted global BCE, and weighted geometric supervision. Checkpoints store state dictionaries for the patch feature embedder, geometric encoder, and prompt learner, plus epoch and loss.

Defaults visible in the parser include contrastive geometric loss, max FPFH aggregation, `global_alpha=0.5`, global loss weight 0.5, and geometric loss weight 0.1. Historical experiment scripts/configs may override these; use saved per-run configurations and logs as authoritative. This archive task did not retrain models.
