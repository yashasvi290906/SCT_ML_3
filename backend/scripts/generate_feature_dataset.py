#!/usr/bin/env python3
"""Generate the complete feature dataset from organised images.

Usage::

    python scripts/generate_feature_dataset.py
    python scripts/generate_feature_dataset.py --dataset-dir datasets/raw --output-dir datasets/processed --backend opencv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_app_dir = Path(__file__).resolve().parent.parent
if str(_app_dir) not in sys.path:
    sys.path.insert(0, str(_app_dir))

from app.features.feature_generator import generate_feature_dataset
from app.features.hog import HogBackend, HogConfig
from app.preprocessing import PreprocessingPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate feature dataset from organised Oxford-IIIT Pet Dataset images.",
    )
    parser.add_argument(
        "--dataset-dir", default=None,
        help="Organised dataset directory (default: datasets/raw)",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Output directory for feature files (default: datasets/processed)",
    )
    parser.add_argument(
        "--target-size", type=int, nargs=2, default=None, metavar=("W", "H"),
        help="Preprocessing target size (default: 128 128)",
    )
    parser.add_argument(
        "--backend", choices=["skimage", "opencv"], default=None,
        help="HOG backend (default: skimage)",
    )
    parser.add_argument(
        "--orientations", type=int, default=None,
        help="HOG orientation bins (default: 9)",
    )
    parser.add_argument(
        "--pixels-per-cell", type=int, nargs=2, default=None, metavar=("W", "H"),
        help="HOG pixels per cell (default: 8 8)",
    )
    parser.add_argument(
        "--cells-per-block", type=int, nargs=2, default=None, metavar=("W", "H"),
        help="HOG cells per block (default: 2 2)",
    )
    parser.add_argument(
        "--block-norm", choices=["L1", "L1-sqrt", "L2", "L2-Hys"], default=None,
        help="HOG block normalisation (default: L2-Hys)",
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Limit processing to N images (for testing)",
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

    pp = None
    if args.target_size:
        pp = PreprocessingPipeline(target_size=tuple(args.target_size))

    hc = None
    if any([args.backend, args.orientations, args.pixels_per_cell,
            args.cells_per_block, args.block_norm]):
        hc = HogConfig()
        if args.backend:
            hc = HogConfig(
                backend=HogBackend(args.backend),
                orientations=hc.orientations,
                pixels_per_cell=hc.pixels_per_cell,
                cells_per_block=hc.cells_per_block,
                block_norm=hc.block_norm,
            )
        if args.orientations:
            hc = HogConfig(
                backend=hc.backend,
                orientations=args.orientations,
                pixels_per_cell=hc.pixels_per_cell,
                cells_per_block=hc.cells_per_block,
                block_norm=hc.block_norm,
            )
        if args.pixels_per_cell:
            hc = HogConfig(
                backend=hc.backend,
                orientations=hc.orientations,
                pixels_per_cell=tuple(args.pixels_per_cell),
                cells_per_block=hc.cells_per_block,
                block_norm=hc.block_norm,
            )
        if args.cells_per_block:
            hc = HogConfig(
                backend=hc.backend,
                orientations=hc.orientations,
                pixels_per_cell=hc.pixels_per_cell,
                cells_per_block=tuple(args.cells_per_block),
                block_norm=hc.block_norm,
            )
        if args.block_norm:
            hc = HogConfig(
                backend=hc.backend,
                orientations=hc.orientations,
                pixels_per_cell=hc.pixels_per_cell,
                cells_per_block=hc.cells_per_block,
                block_norm=args.block_norm,
            )

    report = generate_feature_dataset(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        preprocessing=pp,
        hog_config=hc,
        max_samples=args.max_samples,
    )

    print()
    print("=" * 56)
    print("  Feature Generation Complete")
    print("=" * 56)
    print(f"  Samples:          {report.n_samples}")
    print(f"  Feature dim:      {report.n_features}")
    print(f"  Breeds:           {report.n_breeds}")
    print(f"  Cat / Dog:        {report.cat_images} / {report.dog_images}")
    print(f"  Skipped:          {report.n_skipped}")
    print(f"  Failed:           {report.n_failed}")
    print(f"  Time:             {report.elapsed_seconds:.2f}s")
    print(f"  Output:           {report.output_dir}")
    print(f"  Report:           {Path(report.output_dir) / 'feature_generation_report.md'}")
    print("=" * 56)


if __name__ == "__main__":
    main()
