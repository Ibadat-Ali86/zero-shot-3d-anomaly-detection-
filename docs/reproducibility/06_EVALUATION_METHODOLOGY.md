# Evaluation methodology

`test_standard_aupro.py` is the standard thresholded region-overlap AU-PRO implementation; `test.py` is retained for legacy compatibility and its historical point-coverage style AUPRO is not standard AU-PRO. The scripts report object- and point-level ranking metrics including AUROC, AP, F1max and AU-PRO variants. Point predictions are expanded from patch scores using patch membership; when preprocessing metadata is available, sampled scores can be mapped back to full-resolution point clouds using nearest sampled points / stored indices.

The released README describes the current standard evaluator's object score as a weighted global probability plus a top-ratio mean over patch probabilities; archived reproduction scripts can implement other formulas. Do not conflate these protocols. Consult the evaluator and per-experiment command snapshots for a given CSV.
