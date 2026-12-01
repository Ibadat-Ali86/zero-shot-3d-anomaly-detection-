from pathlib import Path
from collections import Counter
from hashlib import sha256
from data.anomaly_datasets import PointCloudDataset as D

configs = [
    ("Real3D", "car", Path("data/Real3D-AD-2048-clean-npz")),
    (
        "AnomalyShapeNet", "jar0",
        Path("data/AnomalyShapeNet-2048-clean-npz")
        if Path("data/AnomalyShapeNet-2048-clean-npz").is_dir()
        else Path("data/AnomalyShapeNet-2048-npz")
    ),
]

for name, source, root in configs:
    print(f"\n=== {name} ===", flush=True)
    assert root.is_dir(), f"Dataset directory missing: {root}"

    classes = list(D.PRESETS[name])
    assert source in classes
    assert len(set(classes)) == len(classes)

    heldout_classes = [c for c in classes if c != source]

    train = D(
        root_dir=str(root), split="test",
        classes=[source], dataset_name=name
    )
    evaluate = D(
        root_dir=str(root), split="test",
        classes=heldout_classes, dataset_name=name
    )

    assert len(train) >= 2, "Insufficient source training samples"
    assert len(evaluate) > 0

    train_paths = {str(Path(p).resolve()) for p in train.samples}
    eval_paths = {str(Path(p).resolve()) for p in evaluate.samples}

    assert len(train_paths) == len(train.samples)
    assert len(eval_paths) == len(evaluate.samples)
    assert train_paths.isdisjoint(eval_paths), "FILE PATH LEAKAGE"

    source_index = classes.index(source)
    assert all(i == source_index for i in train.categories)
    assert all(i != source_index for i in evaluate.categories)

    train_hashes = {
        sha256(Path(p).read_bytes()).hexdigest()
        for p in train_paths
    }

    eval_hashes = {
        sha256(Path(p).read_bytes()).hexdigest()
        for p in eval_paths
    }

    assert train_hashes.isdisjoint(eval_hashes), (
        "DUPLICATE FILE CONTENT BETWEEN TRAIN AND EVALUATION"
    )

    print("Dataset root:", root)
    print("Source category:", source)
    print("Source samples:", len(train))
    print("Held-out categories:", len(heldout_classes))
    print("Held-out samples:", len(evaluate))
    print("Category/path/content separation: PASS")

    for cls in classes:
        dataset = D(
            root_dir=str(root), split="test",
            classes=[cls], dataset_name=name
        )

        assert len(dataset) >= 2, f"Too few samples: {cls}"

        labels = []
        for sample in dataset:
            assert sample["points"].shape[0] == 2048, (
                f"Wrong point count: {sample['path']}"
            )
            assert sample["labels"].numel() == 2048
            labels.append(int((sample["labels"] > 0).any().item()))

        counts = Counter(labels)
        assert counts[0] > 0 and counts[1] > 0, (
            f"Missing normal or anomalous samples: {cls}"
        )

        print(
            f"{cls}: normal={counts[0]}, anomalous={counts[1]}"
        )

    print(f"{name}: PREFLIGHT PASS")

print("\nBOTH DATASETS: PREFLIGHT PASS")
