# Reproducibility limitations

- Raw datasets and pretrained weights are local, large artifacts; this repository does not redistribute them.
- Native point-cloud/CUDA extensions are toolchain-sensitive.
- Released training code has an audited prompt-gradient discrepancy described in `10_IMPLEMENTATION_AUDIT.md`.
- Historical runs use distinct scoring and AU-PRO formulas; legacy AU-PRO and corrected standard AU-PRO are not interchangeable.
- Anomaly-ShapeNet final full-category run has one seed; no seed variance is available.
- The current source has a possible geometric supervision width mismatch: `geo_dim=33` while FPFH target assembly appears to concatenate 33 FPFH + 3 normal + 4 curvature values. Archived logs show successful runs, so run-code provenance remains unresolved.
- Some result folders are partial investigations or smoke tests. Folder presence alone does not establish completion.
- The supplied V6 summary should be checked against source CSVs before publication.
- Machine environment is time-specific; the current named environment differs from the base shell.
- Exact CVPR reproduction is not claimed for every described component.
