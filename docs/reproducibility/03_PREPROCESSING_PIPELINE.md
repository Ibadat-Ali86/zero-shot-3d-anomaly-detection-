# Preprocessing pipeline

Verified from `utils/processing_real3d.py`: read PCD XYZ through Open3D; read pointwise GT text as XYZ plus label; normalize each cloud using centroid and maximum radius; sample a fixed point count with FPS; persist `.npz` metadata including selected row indices so sampled predictions can be mapped back. Normal test samples are identified by dataset-specific filename conventions. The script supports legacy NPY output, but NPZ is the documented metadata-preserving format.

The actual experiment configurations and scripts should be treated as the source for each historical run. The currently available local variants include `data/Real3D-AD-2048-clean-npz`, `data/AnomalyShapeNet-2048-clean-npz`, `data/AnomalyShapeNet-2048-npz`, raw/extracted trees, and other variants; these names are not proof that every variant was used for every run.
