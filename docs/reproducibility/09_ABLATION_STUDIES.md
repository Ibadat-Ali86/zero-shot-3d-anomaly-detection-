# Ablation and candidate studies

The local archive contains `results/cosine_training_ablation`, `results/point_logit_ablation`, normalization/formula verification folders, and `results/paper_claimed_cvpr2026_v10_promptfix`. Preserve each as its own study. The cosine study has companion `train_cosine.py` and `test_cosine.py` under `btp_repro_tools/cosine_training_ablation`; its report describes a materially lower performance in a matched comparison. The prompt-fix V10 implementation is an experimental candidate, not verified historical CVPR code.

Do not substitute ablation or V10 values for primary final results. Review each experiment's saved CSVs, configs, and logs before drawing conclusions.
