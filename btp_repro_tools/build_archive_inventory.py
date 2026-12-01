#!/usr/bin/env python3
"""Build a metadata-only SHA-256 inventory without traversing .git or following symlinks."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def classify(relative: str, size: int | None) -> tuple[str, str]:
    lower = relative.lower()
    suffix = Path(lower).suffix
    if lower.startswith(("data/", "downloads/")):
        return "dataset/download", "preserve-local; redistribution and size not verified"
    if lower.startswith("pretrained/"):
        return "third-party pretrained weight", "preserve-local pending redistribution permission"
    if suffix in {".pth", ".pt", ".ckpt", ".bin"} or (size is not None and size >= 100_000_000):
        return "checkpoint/model weight", "preserve-local; LFS/storage availability must be verified"
    if lower.startswith(("results/", "outputs/")):
        return "experiment artifact", "review and selectively stage; large/private-path artifacts may be excluded"
    if "__pycache__" in lower or suffix == ".pyc":
        return "generated cache", "exclude generated cache"
    if suffix in {".py", ".sh"}:
        return "source/script", "Git candidate after safety review"
    if suffix in {".yaml", ".yml", ".toml", ".ini"} or "config" in lower:
        return "configuration", "Git candidate after safety review"
    if suffix in {".csv", ".json", ".jsonl", ".log", ".txt", ".md"}:
        return "result/document", "Git candidate after privacy and size review"
    return "other", "review manually"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("docs/reproducibility/file_inventory.jsonl"))
    args = parser.parse_args()
    root = args.root.resolve()
    output = (root / args.output).resolve() if not args.output.is_absolute() else args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for directory, names, files in os.walk(root, followlinks=False):
        base = Path(directory)
        names[:] = [name for name in names if name != ".git"]
        for name in list(names) + files:
            path = base / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                target = os.path.relpath(os.path.realpath(path), root)
                resolved = root / target
                size = resolved.stat().st_size if resolved.is_file() else None
                record = {
                    "path": relative,
                    "extension": "[symlink]",
                    "bytes": size,
                    "sha256": sha256_file(resolved) if resolved.is_file() else None,
                    "symlink_target_relative": target,
                    "category": "symlink alias",
                    "github_handling": "preserve relative target; do not publish absolute local paths",
                }
                records.append(record)
                if name in names:
                    names.remove(name)
                continue
            if not path.is_file() or path.resolve() == output:
                continue
            size = path.stat().st_size
            category, handling = classify(relative, size)
            parts = relative.split("/")
            experiment = next((part for part in parts if part.startswith(("paper_claimed", "BTP_FYP", "anomaly_shapenet", "btp_standard", "cosine_", "point_logit", "cvpr_", "shapenet_", "exhaustive_"))), None)
            records.append({
                "path": relative,
                "extension": path.suffix.lower() or "[none]",
                "bytes": size,
                "sha256": sha256_file(path),
                "experiment_association": experiment,
                "category": category,
                "github_handling": handling,
            })
    records.sort(key=lambda item: item["path"])
    with output.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
    print(f"Wrote {len(records)} inventory records to {output.relative_to(root)}")


if __name__ == "__main__":
    main()
