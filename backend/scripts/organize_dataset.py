#!/usr/bin/env python3
"""CLI entry point for organising the Oxford-IIIT Pet Dataset.

Usage::

    # Default paths (relative to the ``backend/`` directory):
    python scripts/organize_dataset.py

    # Custom paths:
    python scripts/organize_dataset.py          \\
        --list-path datasets/raw/annotations/list.txt   \\
        --image-dir datasets/raw/catvdog-images         \\
        --output-dir datasets/raw
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow running from the ``backend/`` directory.
_app_dir = Path(__file__).resolve().parent.parent
if str(_app_dir) not in sys.path:
    sys.path.insert(0, str(_app_dir))

from app.dataset import DatasetOrganizer


def _resolve(path: str | None, default: str) -> Path:
    return Path(path).resolve() if path else (Path.cwd() / default).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Organise the Oxford-IIIT Pet Dataset into a breed-based folder structure.",
    )
    parser.add_argument(
        "--list-path",
        default=None,
        help="Path to list.txt (default: datasets/raw/annotations/list.txt)",
    )
    parser.add_argument(
        "--trainval-path",
        default=None,
        help="Path to trainval.txt (default: same directory as list.txt)",
    )
    parser.add_argument(
        "--test-path",
        default=None,
        help="Path to test.txt (default: same directory as list.txt)",
    )
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Directory containing raw images (default: datasets/raw/catvdog-images)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Root output directory (default: datasets/raw)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug-level logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    list_path = _resolve(args.list_path, "datasets/raw/annotations/list.txt")
    trainval_path = _resolve(args.trainval_path, "datasets/raw/annotations/trainval.txt")
    test_path = _resolve(args.test_path, "datasets/raw/annotations/test.txt")
    image_dir = _resolve(args.image_dir, "datasets/raw/catvdog-images")
    output_dir = _resolve(args.output_dir, "datasets/raw")

    log = logging.getLogger("organize")
    log.info("List file:    %s", list_path)
    log.info("Train/val:    %s", trainval_path)
    log.info("Test:         %s", test_path)
    log.info("Image dir:    %s", image_dir)
    log.info("Output dir:   %s", output_dir)
    log.info("")

    org = DatasetOrganizer(
        list_path=list_path,
        trainval_path=trainval_path,
        test_path=test_path,
        image_dir=image_dir,
        output_dir=output_dir,
    )
    result = org.run()

    log.info("")
    log.info("=== Organisation Complete ===")
    log.info("Total annotations: %d", result.total_annotations)
    log.info("Total breeds:      %d (%d cats, %d dogs)", result.total_breeds, result.cat_breeds, result.dog_breeds)
    log.info("Organised:         %d", result.organized)
    log.info("Skipped:           %d", result.skipped)
    log.info("Missing:           %d", result.missing)
    log.info("Corrupted:         %d", result.corrupted)
    log.info("Train:             %d", result.train_count)
    log.info("Test:              %d", result.test_count)
    if result.warnings:
        log.warning("Warnings:")
        for w in result.warnings:
            log.warning("  - %s", w)


if __name__ == "__main__":
    main()
