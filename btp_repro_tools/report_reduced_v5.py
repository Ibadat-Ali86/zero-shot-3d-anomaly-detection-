import csv, json, math, os, statistics
from pathlib import Path
from data.anomaly_datasets import PointCloudDataset as D

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

OLD = ROOT/"results/paper_claimed_cvpr2026_v3/pilot"
NEW = ROOT/"results/paper_claimed_cvpr2026_v5/released_script_seed111"

SOURCES = {
    "Real3D": ("car", "chicken", "gemstone"),
    "AnomalyShapeNet": ("jar0", "cup0", "bowl5")
}

METRICS = {
    "Object AUROC": "obj_AUROC",
    "Object AP": "obj_AP",
    "Object F1max": "obj_F1max",
    "Point AUROC": "point_AUROC",
    "Point AP": "point_AP",
    "Historical point coverage AUC": "point_AUPRO"
}

records = []
summaries = []

for ds, sources in SOURCES.items():
    for source in sources:
        reused = (ds, source) in (
            ("Real3D", "car"),
            ("AnomalyShapeNet", "jar0")
        )

        base = OLD if reused else NEW
        rel = Path(ds)/source/"run_00_seed111"

        checkpoint = base/"train"/rel/"best.pth"
        config = base/"train"/rel/"config.json"
        evaluation = base/"eval"/rel
        csv_path = evaluation/"test_per_class.csv"

        assert checkpoint.is_file()
        assert config.is_file()
        assert (evaluation/".complete").is_file()

        cfg = json.loads(config.read_text())
        assert cfg["train_class"] == source
        assert cfg["train_split"] == "test"
        assert cfg["seed"] == 111
        assert cfg["epochs"] == 100
        assert cfg["num_points"] == 2048
        assert cfg["n_ctx"] == 4
        assert cfg["batch_size"] == 2
        assert abs(cfg["global_alpha"] - 0.5) < 1e-10

        with csv_path.open(newline="") as f:
            rows = list(csv.DictReader(f))

        classes = set(D.PRESETS[ds])
        assert len(rows) == len(classes)
        assert {r["class"] for r in rows} == classes

        for row in rows:
            assert row["train_class"] == source
            assert Path(row["checkpoint"]).resolve() == checkpoint.resolve()

            values = [float(row[k]) for k in METRICS.values()]
            if row["class"] == source:
                assert all(math.isnan(v) for v in values)
            else:
                assert all(math.isfinite(v) for v in values)

        heldout = [r for r in rows if r["class"] != source]
        assert len(heldout) == len(classes) - 1

        for label, key in METRICS.items():
            records.append({
                "dataset": ds,
                "training_source": source,
                "seed": 111,
                "metric": label,
                "value_pct": 100 * statistics.mean(
                    float(r[key]) for r in heldout
                ),
                "origin": "v3_pilot" if reused else "v5_new",
                "checkpoint": str(checkpoint),
                "evaluation_csv": str(csv_path)
            })

    for label in METRICS:
        vals = [
            r["value_pct"] for r in records
            if r["dataset"] == ds and r["metric"] == label
        ]
        assert len(vals) == 3

        result = {
            "dataset": ds,
            "metric": label,
            "mean_pct": statistics.mean(vals),
            "n_training_sources": 3,
            "n_seeds": 1,
            "seed_std_pct": ""
        }
        summaries.append(result)

out = NEW/"reports"
out.mkdir(parents=True, exist_ok=True)

for filename, data in [
    ("per_source_seed111.csv", records),
    ("summary_three_sources_seed111.csv", summaries)
]:
    with (out/filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

for r in summaries:
    print(
        f"{r['dataset']} | {r['metric']}: "
        f"{r['mean_pct']:.2f}%"
    )

print("SIX-SOURCE RESULT VALIDATION: PASS")
print("Reports:", out)
