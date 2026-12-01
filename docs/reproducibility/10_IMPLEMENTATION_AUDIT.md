# Implementation audit

## Prompt-learning path
In `train.py::train_one_run` (currently lines 209–210), the code obtains `_, tokenized_prompts = prompt_learner()` and sends the token IDs to `encoder.encode_text_from_tokens(...)`. `HybridPromptLearner.forward()` (see `models/customized_network/HybridPromptLearner.py`) constructs a `prompts` tensor containing the learnable context but also returns token IDs. `ulip2_encoder.py::encode_text_from_tokens` encodes token IDs through the pretrained text model under a no-gradient path. Token IDs are discrete and contain no computational connection to the context parameter, so the learned `ctx` is not optimized through this call. This is a source-level interpretation; it does not establish the state of every historical checkpoint.

This behavior differs from learnable soft-prompt training, which must feed prompt embeddings into a gradient-enabled text transformer. Keep the V10 prompt-fix candidate and its checkpoints/results distinct from released-path experiments. No source was altered during the archive work.

## Scoring
The audited utilities calculate patch anomaly logits from patch/text similarities; the original audited path does not L2-normalize patch embeddings before this similarity. Global anomaly scoring applies temperature scaling. V6 archived evaluator code combines global and maximum patch logits using `global_alpha`. Diagnostic scales should be cited from their own saved outputs, not generalized beyond that run. `test_standard_aupro.py` and the current public README describe a top-ratio mean probability aggregation in a separate standard evaluation path.

Line references can shift; current references are `train.py:209-210`, `models/customized_network/HybridPromptLearner.py::forward`, and `models/ulip2_encoder.py::encode_text_from_tokens`.
