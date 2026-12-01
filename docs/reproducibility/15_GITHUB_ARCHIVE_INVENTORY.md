# GitHub archive inventory and upload policy

At audit, the current `origin` is `https://github.com/wistful-8029/BTP-3DAD.git`; the user-provided URL is `https://github.com/Ibadat-Ali86/zero-shot-3d-anomaly-detection-.git`. These are distinct destinations. The pre-existing remote is preserved. GitHub CLI reports no authenticated account; Git LFS is not installed. The authenticated GitHub integration (login `Ibadat-Ali86`) created `fyp/reproducibility-archive-2026` from the repository’s existing `main` commit. The GitHub CLI itself remains unauthenticated; this branch was published through the connected GitHub integration, not `gh push`.

The working tree is approximately 54 GB. Large data, checkpoints, downloaded archives, model weights, and generated NPZ are excluded from ordinary Git. The local `.gitignore` excludes `results/` and `outputs/`; result summaries, documentation and scripts can be selectively committed, while checkpoint binaries exceed normal GitHub limits. No history rewrite or LFS migration is appropriate.

`file_inventory.jsonl` records path, bytes, SHA-256, extension, category, experiment association and suggested handling for local files. Data/pretrained weights are marked local-only pending redistribution permission; checkpoints are local-only because LFS is unavailable; small source/docs/results text are Git candidates. Inventory itself includes metadata only and no content.





The JSONL inventory lists 19,069 file records including symlink aliases. Regular file payload measured during the initial pass was 61,521,860,356 bytes; symlink aliases are recorded by relative target and target hash. `.git` and the self-referential inventory file are excluded. Re-run the inventory after adding files.


The final archive SHA-256 backup manifest was cross-checked against current files: 1,414/1,414 entries matched, with zero missing files and zero hash mismatches.


No `LICENSE` file was present in the inspected local repository. No license was invented; repository owners should choose and add an appropriate license before public redistribution.
