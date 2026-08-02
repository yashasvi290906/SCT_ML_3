#!/usr/bin/env python3
"""Generate HOG feature visualisation samples from the organised dataset.

Usage::

    python scripts/visualize_features.py
    python scripts/visualize_features.py --dataset-dir datasets/raw --samples one_per_breed
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_app_dir = Path(__file__).resolve().parent.parent
if str(_app_dir) not in sys.path:
    sys.path.insert(0, str(_app_dir))

from app.config.dataset import dataset_config
from app.features.hog import HogConfig
from app.features.visualization import FeatureVisualizer, SampleSpec
from app.preprocessing import PreprocessingPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate HOG feature visualisation samples.",
    )
    parser.add_argument(
        "--dataset-dir", default=None,
        help="Organised dataset directory (default: datasets/raw)",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Output directory for visualisations (default: artifacts/feature_visualization)",
    )
    parser.add_argument(
        "--samples", choices=["one_per_breed", "fixed_count", "percentage"],
        default="one_per_breed",
        help="Sampling strategy (default: one_per_breed)",
    )
    parser.add_argument(
        "--count", type=int, default=10,
        help="Number of samples for 'fixed_count' strategy",
    )
    parser.add_argument(
        "--percentage", type=float, default=0.05,
        help="Percentage for 'percentage' strategy (0.0-1.0)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility",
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
    output_dir = _resolve(args.output_dir, "artifacts/feature_visualization")

    spec = SampleSpec(
        strategy=args.samples,
        count=args.count,
        percentage=args.percentage,
        seed=args.seed,
    )

    viz = FeatureVisualizer(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        preprocessing=PreprocessingPipeline(target_size=dataset_config.IMAGE_SIZE),
        hog_config=HogConfig(),
        sample_spec=spec,
    )
    report = viz.run()

    print()
    print("=" * 56)
    print("  Feature Visualization Complete")
    print("=" * 56)
    print(f"  Breeds sampled:  {report.total_breeds}")
    print(f"  Samples saved:   {report.total_samples}")
    print(f"  Warnings:        {len(report.warnings)}")
    print(f"  Output:          {output_dir}")
    print(f"  Report:          {output_dir}/visualization_report.md")
    print("=" * 56)


def _resolve(val: str | None, default: str) -> Path:
    return Path(val).resolve() if val else (Path.cwd() / default).resolve()


if __name__ == "__main__":
    main()
