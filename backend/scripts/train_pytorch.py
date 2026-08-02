#!/usr/bin/env python3
"""Train the PyTorch deep learning classifier.

Usage:
    python scripts/train_pytorch.py
    python scripts/train_pytorch.py --resume ml/pytorch/checkpoints/last_model.pth
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_app_dir = Path(__file__).resolve().parent.parent
if str(_app_dir) not in sys.path:
    sys.path.insert(0, str(_app_dir))

from ml.pytorch.config import config
from ml.pytorch.train import train_pipeline
from ml.pytorch.evaluate import evaluate_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch classifier")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint path")
    parser.add_argument("--evaluate-only", default=None,
                        help="Skip training, evaluate a checkpoint")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override batch size")
    parser.add_argument("--model", choices=["efficientnet_b0", "efficientnet_b3", "resnet50"],
                        default=None, help="Override model architecture")
    parser.add_argument("--verbose", "-v", action="store_true", help="Debug logging")
    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.batch_size:
        config.batch_size = args.batch_size
    if args.model:
        config.model_name = args.model

    if args.evaluate_only:
        logging.getLogger().info("Evaluation only: %s", args.evaluate_only)
        metrics = evaluate_model(args.evaluate_only)
        print("\n" + "=" * 50)
        print("  TEST METRICS")
        print("=" * 50)
        for k, v in sorted(metrics.items()):
            if k in ("per_class_accuracy", "top_confused_pairs"):
                continue
            print(f"  {k}: {v}")
        print("=" * 50)
        return

    logging.getLogger().info("Starting training: model=%s batch=%d device=%s",
                              config.model_name, config.batch_size, config.device)
    history = train_pipeline(resume_from=args.resume)

    best_ckpt = config.output_dir / "best_model.pth"
    if best_ckpt.exists():
        logging.getLogger().info("Evaluating best checkpoint on test set...")
        evaluate_model(best_ckpt)

    print("\n" + "=" * 50)
    print("  TRAINING COMPLETE")
    print("=" * 50)
    print(f"  Model:     {config.model_name}")
    print(f"  Device:    {config.device}")
    print(f"  Checkpoints: {config.output_dir}")
    print(f"  Best val acc: {history.get('stage2_val_acc', ['N/A'])[-1] if history.get('stage2_val_acc') else 'N/A'}")
    print("=" * 50)


if __name__ == "__main__":
    main()
