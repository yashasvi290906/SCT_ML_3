#!/usr/bin/env python3
"""Explainability CLI — Grad-CAM explanations for single images, folders or
the validation dataset.

Usage:
    python scripts/explain.py --input path/to/image.jpg
    python scripts/explain.py --input path/to/folder --method gradcam++
    python scripts/explain.py --dataset --limit 20 --output-dir reports/explainability
    python scripts/explain.py --input image.jpg --target-class 5 --target-class 9
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

_app_dir = Path(__file__).resolve().parent.parent
if str(_app_dir) not in sys.path:
    sys.path.insert(0, str(_app_dir))

from app.services.explainability import (
    CAMFactory,
    ExplainabilityEngine,
    InvalidImageError,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain predictions with CAM methods")
    parser.add_argument("--checkpoint", default="ml/pytorch/checkpoints/best_model.pth",
                        help="Path to the trained checkpoint")
    parser.add_argument("--input", default=None,
                        help="Image file or folder of images to explain")
    parser.add_argument("--dataset", action="store_true",
                        help="Explain the validation dataset (same split as training)")
    parser.add_argument("--output-dir", default="reports/explainability",
                        help="Directory for all generated artifacts")
    parser.add_argument("--method", default="gradcam",
                        choices=CAMFactory.available(),
                        help="CAM algorithm")
    parser.add_argument("--target-layer", default=None,
                        help="Explicit target layer (e.g. 'features.8'); default: auto")
    parser.add_argument("--target-class", action="append", type=int, default=None,
                        help="Explain a specific class index (repeatable); default: predicted class")
    parser.add_argument("--opacity", type=float, default=0.6,
                        help="Overlay opacity in [0, 1] (default 0.6)")
    parser.add_argument("--colormap", default="jet",
                        choices=["jet", "inferno", "viridis", "magma"],
                        help="Heatmap colormap (default jet)")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Number of images per forward pass (1)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Maximum number of images to process (folder/dataset modes)")
    parser.add_argument("--device", default=None,
                        help="Device override, e.g. 'cpu' or 'cuda:0'")
    parser.add_argument("--verbose", "-v", action="store_true", help="Debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("explain")

    if args.input is None and not args.dataset:
        parser.error("Provide --input or --dataset")

    device = torch.device(args.device) if args.device else None

    with ExplainabilityEngine(
        checkpoint_path=args.checkpoint,
        method=args.method,
        target_layer=args.target_layer,
        device=device,
        top_k=3,
        opacity=args.opacity,
        colormap=args.colormap,
        output_dir=args.output_dir,
    ) as engine:
        try:
            if args.dataset:
                results = engine.explain_dataset(limit=args.limit)
            elif Path(args.input).is_dir():
                results = engine.explain_folder(args.input, limit=args.limit)
            else:
                results = [engine.explain_image(
                    _load_single(args.input),
                    target_classes=args.target_class,
                    image_path=str(args.input),
                )]
        except InvalidImageError as exc:
            log.error("Image error: %s", exc)
            sys.exit(1)

    print("\n" + "=" * 60)
    print("  EXPLAINABILITY SUMMARY")
    print("=" * 60)
    for result in results:
        stats = result.activation_stats.get(result.primary_class(), {})
        coverage = stats.get("coverage", 0.0)
        region = result.explanations.get(
            result.primary_class(), {}
        ).get("most_influential_region", "n/a")
        print(
            f"  {result.image_path or '(image)':<60s}\n"
            f"    -> {result.prediction} ({result.confidence * 100:.2f}%)\n"
            f"    -> {result.method}@{result.target_layer} | coverage={coverage * 100:.1f}% "
            f"| region={region} | inference={result.timings.get('inference_ms', 0):.0f}ms"
        )
    print("=" * 60)
    print(f"  Output directory: {args.output_dir}")
    print("=" * 60)


def _load_single(path: str):
    from app.services.explainability.utils import load_image
    return load_image(path)


if __name__ == "__main__":
    main()
