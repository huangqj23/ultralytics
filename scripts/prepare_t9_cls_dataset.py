#!/usr/bin/env python3
"""Prepare T9_DATA for Ultralytics YOLO classification.

Maps original classes to three targets:
  - RepairOK  -> RepairOK
  - RepairNG  -> RepairNG
  - all others -> Repair

Splits train/val 80:20 independently per target class (stratified by class count).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
TARGET_CLASSES = ("Repair", "RepairOK", "RepairNG")


def map_class(original_class: str) -> str:
    if original_class == "RepairOK":
        return "RepairOK"
    if original_class == "RepairNG":
        return "RepairNG"
    return "Repair"


def file_hash(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_images(source_root: Path) -> list[tuple[Path, str, str]]:
    """Return (image_path, original_class, dataset_name) with content deduplication."""
    seen_hashes: set[str] = set()
    images: list[tuple[Path, str, str]] = []

    for dataset_dir in sorted(source_root.iterdir()):
        if not dataset_dir.is_dir():
            continue
        images_dir = dataset_dir / "Images"
        if not images_dir.exists():
            continue

        for class_dir in sorted(images_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            original_class = class_dir.name
            for image_path in sorted(class_dir.iterdir()):
                if image_path.suffix.lower() not in IMG_EXTS:
                    continue
                digest = file_hash(image_path)
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                images.append((image_path, original_class, dataset_dir.name))

    return images


def unique_link_name(image_path: Path, dataset_name: str) -> str:
    """Avoid basename collisions across source datasets."""
    dataset_tag = dataset_name.split("_")[-1] if "_" in dataset_name else dataset_name
    return f"{dataset_tag}__{image_path.name}"


def split_by_class(
    images: list[tuple[Path, str, str]],
    train_ratio: float,
    seed: int,
) -> tuple[dict[str, list[tuple[Path, str, str]]], dict[str, list[tuple[Path, str, str]]]]:
    by_target: dict[str, list[tuple[Path, str, str]]] = defaultdict(list)
    for item in images:
        by_target[map_class(item[1])].append(item)

    rng = random.Random(seed)
    train: dict[str, list[tuple[Path, str, str]]] = {}
    val: dict[str, list[tuple[Path, str, str]]] = {}

    for target_class in TARGET_CLASSES:
        items = by_target.get(target_class, [])
        rng.shuffle(items)
        split_idx = int(len(items) * train_ratio)
        train[target_class] = items[:split_idx]
        val[target_class] = items[split_idx:]

    return train, val


def materialize_split(
    split_data: dict[str, list[tuple[Path, str, str]]],
    split_dir: Path,
    use_symlink: bool,
) -> None:
    for target_class in TARGET_CLASSES:
        class_dir = split_dir / target_class
        class_dir.mkdir(parents=True, exist_ok=True)

        for image_path, _, dataset_name in split_data.get(target_class, []):
            dst = class_dir / unique_link_name(image_path, dataset_name)
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if use_symlink:
                dst.symlink_to(image_path.resolve())
            else:
                shutil.copy2(image_path, dst)


def build_dataset(
    source_root: Path,
    output_root: Path,
    train_ratio: float = 0.8,
    seed: int = 42,
    use_symlink: bool = True,
) -> dict:
    images = collect_images(source_root)
    train, val = split_by_class(images, train_ratio=train_ratio, seed=seed)

    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)

    materialize_split(train, output_root / "train", use_symlink=use_symlink)
    materialize_split(val, output_root / "val", use_symlink=use_symlink)

    original_counts: dict[str, int] = defaultdict(int)
    for _, original_class, _ in images:
        original_counts[original_class] += 1

    summary = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "train_ratio": train_ratio,
        "seed": seed,
        "use_symlink": use_symlink,
        "total_unique_images": len(images),
        "original_class_counts": dict(sorted(original_counts.items())),
        "target_class_counts": {
            cls: len([1 for _, original, _ in images if map_class(original) == cls])
            for cls in TARGET_CLASSES
        },
        "train_counts": {cls: len(train.get(cls, [])) for cls in TARGET_CLASSES},
        "val_counts": {cls: len(val.get(cls, [])) for cls in TARGET_CLASSES},
    }

    with (output_root / "dataset_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare T9 classification dataset for Ultralytics YOLO.")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "T9_DATA",
        help="Path to T9_DATA root directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets" / "T9-cls",
        help="Output dataset root (train/ and val/ will be created here)",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio per class")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for per-class split")
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of creating symlinks",
    )
    args = parser.parse_args()

    summary = build_dataset(
        source_root=args.source,
        output_root=args.output,
        train_ratio=args.train_ratio,
        seed=args.seed,
        use_symlink=not args.copy,
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nDataset ready at: {args.output}")
    print("Train with: model.train(data='datasets/T9-cls', ...)")


if __name__ == "__main__":
    main()
