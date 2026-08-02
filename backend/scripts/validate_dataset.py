#!/usr/bin/env python3
"""CLI entry point for verifying the organised Oxford-IIIT Pet Dataset.

Usage::

    python scripts/validate_dataset.py
    python scripts/validate_dataset.py --dataset-dir datasets/raw
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_app_dir = Path(__file__).resolve().parent.parent
if str(_app_dir) not in sys.path:
    sys.path.insert(0, str(_app_dir))

from app.dataset.verifier import DatasetVerifier


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify the integrity of the organised Oxford-IIIT Pet Dataset.",
    )
    parser.add_argument(
        "--dataset-dir", default=None,
        help="Organised dataset directory (default: datasets/raw)",
    )
    parser.add_argument(
        "--list-path", default=None,
        help="Path to list.txt (default: datasets/raw/annotations/list.txt)",
    )
    parser.add_argument(
        "--trainval-path", default=None,
        help="Path to trainval.txt (default: same dir as list.txt)",
    )
    parser.add_argument(
        "--test-path", default=None,
        help="Path to test.txt (default: same dir as list.txt)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    dataset_dir = _resolve(args.dataset_dir, "datasets/raw")
    list_path = _resolve(args.list_path, "datasets/raw/annotations/list.txt")

    verifier = DatasetVerifier(
        dataset_dir=dataset_dir,
        list_path=list_path,
        trainval_path=args.trainval_path,
        test_path=args.test_path,
    )
    result = verifier.run()

    print()
    print("=" * 56)
    print("  Dataset Validation Complete")
    print("=" * 56)
    print(f"  Total images:        {result.total_images}")
    print(f"  Total breeds:        {result.total_breeds} ({result.cat_breeds} cats, {result.dog_breeds} dogs)")
    print(f"  Min images/breed:    {result.min_images_per_breed}")
    print(f"  Max images/breed:    {result.max_images_per_breed}")
    print(f"  Avg images/breed:    {result.avg_images_per_breed}")
    print(f"  Missing images:      {len(result.missing_images)}")
    print(f"  Corrupted images:    {len(result.corrupted_images)}")
    print(f"  Breed misplacements: {len(result.incorrect_breed_placement)}")
    print(f"  Empty folders:       {len(result.empty_folders)}")
    print(f"  Duplicate files:     {len(result.duplicate_files)}")
    print(f"  Warnings:            {len(result.warnings)}")
    print()
    if result.warnings:
        print("  Warnings:")
        for w in result.warnings:
            print(f"    - {w}")
    else:
        print("  Dataset is ready for feature extraction.")
    print("=" * 56)

    report_path = Path(dataset_dir) / "dataset_validation_report.md"
    print(f"\n  Report: {report_path}")


def _resolve(val: str | None, default: str) -> Path:
    return Path(val).resolve() if val else (Path.cwd() / default).resolve()


if __name__ == "__main__":
    main()
