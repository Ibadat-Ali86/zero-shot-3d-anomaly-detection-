from pathlib import Path
from hashlib import sha256
from data.anomaly_datasets import PointCloudDataset as D

configs = {
    "Real3D": (
        "data/Real3D-AD-2048-clean-npz",
        ("car", "chicken", "gemstone")
    ),
    "AnomalyShapeNet": (
        "data/AnomalyShapeNet-2048-clean-npz",
        ("jar0", "cup0", "bowl5")
    )
}

def digest(path):
    h = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.digest()

for ds, (root, sources) in configs.items():
    classes = D.PRESETS[ds]

    for source in sources:
        assert source in classes
        heldout = [c for c in classes if c != source]

        train = D(root_dir=root, split="test",
                  classes=[source], dataset_name=ds)
        test = D(root_dir=root, split="test",
                 classes=heldout, dataset_name=ds)

        train_paths = [Path(p).resolve() for p in train.samples]
        test_paths = [Path(p).resolve() for p in test.samples]

        assert train_paths and test_paths
        assert len(set(train_paths)) == len(train_paths)
        assert len(set(test_paths)) == len(test_paths)
        assert set(train_paths).isdisjoint(test_paths)

        source_idx = classes.index(source)
        assert all(c == source_idx for c in train.categories)
        assert all(c != source_idx for c in test.categories)

        train_hashes = {digest(p) for p in train_paths}
        test_hashes = {digest(p) for p in test_paths}
        assert train_hashes.isdisjoint(test_hashes), (
            f"Duplicate data across source and target: {ds}/{source}"
        )

        print(
            f"{ds}/{source}: PASS "
            f"train={len(train_paths)}, heldout={len(test_paths)}",
            flush=True
        )

print("ALL SIX SOURCE-CATEGORY AUDITS: PASS")
