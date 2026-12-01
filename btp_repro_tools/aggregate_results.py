#!/usr/bin/env python3
"""BTP one-vs-rest: validated class-wise and final CSV reports."""

import csv
import math
import statistics
import sys
from pathlib import Path

SOURCES = {
    "AnomalyShapeNet": ["jar0", "cup0", "bowl5"],
    "Real3D": ["car", "chicken", "gemstone"],
}

COUNTS = {"AnomalyShapeNet": 40, "Real3D": 12}

METRICS = {
    "obj_AUROC": "object_auroc_pct",
    "obj_AP": "object_ap_pct",
    "obj_F1max": "object_f1max_pct",
    "point_std_AUPRO": "sampled_aupro_pct",
    "point_AUROC": "sampled_auroc_pct",
    "point_AP": "sampled_ap_pct",
    "full_point_std_AUPRO": "fullres_aupro_pct",
    "full_point_AUROC": "fullres_auroc_pct",
    "full_point_AP": "fullres_ap_pct",
}

TARGETS = {
    "AnomalyShapeNet": (68.37, 75.10, 76.75),
    "Real3D": (66.60, 69.29, 72.84),
}


def write_csv(path, rows):
    assert rows, f"No rows for {path}"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"SAVED: {path} ({len(rows)} rows)")


def stats(values):
    values = list(values)
    mean = round(statistics.mean(values), 5)
    std = (
        round(statistics.stdev(values), 5)
        if len(values) > 1 else ""
    )
    return mean, std


def categories(ds, root):
    root = Path(root)
    assert root.is_dir(), f"Missing dataset: {root}"

    names = sorted(
        p.name for p in root.iterdir()
        if p.is_dir()
        and any((p / "test").glob("*.npz"))
    )

    assert len(names) == COUNTS[ds], (
        f"{ds}: found {len(names)}, "
        f"expected {COUNTS[ds]} classes"
    )

    assert set(SOURCES[ds]).issubset(names)

    return names


def read_run(ds, src, path, root):
    names = categories(ds, root)

    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)

        required = {
            "class",
            "train_class",
            "checkpoint",
            "point_region_count",
            "full_point_region_count",
        } | set(METRICS)

        missing = required - set(reader.fieldnames or [])
        assert not missing, f"Missing CSV columns: {missing}"

        raw = list(reader)

    assert len(raw) == len(names)
    assert {r["class"] for r in raw} == set(names)
    assert all(r["train_class"] == src for r in raw)

    result = []

    for r in raw:
        if r["class"] == src:
            continue

        item = {
            "dataset": ds,
            "source_class": src,
            "target_class": r["class"],
            "seed": 111,
            "checkpoint": r["checkpoint"],
        }

        for key, name in METRICS.items():
            value = float(r[key])

            assert math.isfinite(value), (
                f"Invalid: {ds}/{src}/"
                f"{r['class']}/{key}"
            )

            assert 0 <= value <= 1.000001

            item[name] = round(value * 100, 5)

        for key in (
            "point_region_count",
            "full_point_region_count",
        ):
            assert int(float(r[key])) > 0, (
                f"Missing regions: "
                f"{ds}/{src}/{r['class']}/{key}"
            )

        result.append(item)

    assert len(result) == len(names) - 1

    return result


def export(ds, root, eval_root, report_root):
    names = categories(ds, root)
    results = []

    for src in SOURCES[ds]:
        path = (
            Path(eval_root)
            / ds
            / src
            / "run_00_seed111"
            / "test_per_class.csv"
        )

        results.extend(
            read_run(ds, src, path, root)
        )

    assert len(results) == 3 * (len(names) - 1)

    results.sort(
        key=lambda r: (
            r["source_class"],
            r["target_class"],
        )
    )

    dest = Path(report_root) / ds

    write_csv(
        dest / "per_run_class_wise.csv",
        results,
    )

    columns = list(METRICS.values())
    per_source = []

    for src in SOURCES[ds]:
        subset = [
            r for r in results
            if r["source_class"] == src
        ]

        row = {
            "dataset": ds,
            "source_class": src,
            "seed": 111,
            "unseen_classes": len(subset),
        }

        for col in columns:
            row[col] = stats(
                r[col] for r in subset
            )[0]

        per_source.append(row)

    write_csv(
        dest / "source_run_summary.csv",
        per_source,
    )

    class_rows = []

    for name in names:
        subset = [
            r for r in results
            if r["target_class"] == name
        ]

        expected = 3 - int(name in SOURCES[ds])
        assert len(subset) == expected

        row = {
            "dataset": ds,
            "target_class": name,
            "n_source_models": len(subset),
            "source_models": ";".join(
                r["source_class"] for r in subset
            ),
        }

        for col in columns:
            row[col + "_mean"], row[col + "_std"] = (
                stats(r[col] for r in subset)
            )

        class_rows.append(row)

    write_csv(
        dest / "class_wise_mean_std.csv",
        class_rows,
    )

    final = {
        "dataset": ds,
        "seed": 111,
        "epochs": 100,
        "training_source_count": 3,
        "unseen_source_target_pairs": len(results),
        "aggregation": "mean of 3 source macro-means",
        "std_definition": "sample SD across sources (not seeds)",
    }

    for col in columns:
        final[col + "_mean"], final[col + "_std"] = (
            stats(r[col] for r in per_source)
        )

    write_csv(
        dest / "dataset_final_scores.csv",
        [final],
    )

    comparisons = []

    for col, target in zip(
        columns[:3], TARGETS[ds]
    ):
        comparisons.append({
            "dataset": ds,
            "metric": col,
            "updated_github_pct": target,
            "our_pct": final[col + "_mean"],
            "our_source_sd_pct": final[col + "_std"],
            "difference_pp": round(
                final[col + "_mean"] - target, 5
            ),
        })

    write_csv(
        dest / "paper_comparison.csv",
        comparisons,
    )

    print(f"\nFINAL RESULTS: {ds}")

    for metric in columns[:3]:
        print(
            f"{metric}: "
            f"{final[metric + '_mean']:.2f} +/- "
            f"{final[metric + '_std']:.2f}%"
        )

    datasets_ready = all(
        (
            Path(report_root)
            / name
            / "dataset_final_scores.csv"
        ).exists()
        for name in SOURCES
    )

    if datasets_ready:
        filenames = (
            "per_run_class_wise.csv",
            "class_wise_mean_std.csv",
            "source_run_summary.csv",
            "dataset_final_scores.csv",
            "paper_comparison.csv",
        )

        for filename in filenames:
            combined = []

            for name in SOURCES:
                path = (
                    Path(report_root)
                    / name
                    / filename
                )

                with path.open(newline="") as f:
                    combined.extend(
                        csv.DictReader(f)
                    )

            write_csv(
                Path(report_root)
                / "combined"
                / filename,
                combined,
            )


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "check":
        _, _, ds, src, path, root = sys.argv
        rows = read_run(ds, src, path, root)
        print(
            f"CHECK PASS: {ds}/{src} "
            f"({len(rows)} unseen targets)"
        )

    elif len(sys.argv) == 6 and sys.argv[1] == "export":
        _, _, ds, root, eval_root, report_root = (
            sys.argv
        )
        export(ds, root, eval_root, report_root)

    else:
        sys.exit(
            "Usage: aggregate_results.py "
            "check DATASET SOURCE CSV DATA_ROOT "
            "| export DATASET DATA_ROOT "
            "EVAL_ROOT REPORT_ROOT"
        )
