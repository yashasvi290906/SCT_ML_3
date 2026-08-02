#!/usr/bin/env python3
"""Post-training evaluation CLI.

Generates the full publication-quality evaluation report from a trained
checkpoint (metrics, figures, JSON and Markdown reports):

    reports/figures/*.png
    reports/json/evaluation_report.json
    reports/markdown/evaluation_report.md

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --checkpoint ml/pytorch/checkpoints/best_model.pth
    python scripts/evaluate.py --output-dir reports --dpi 300 --batch-size 16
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

from ml.pytorch.config import config
from ml.pytorch.evaluation import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained PyTorch checkpoint")
    parser.add_argument("--checkpoint", default="ml/pytorch/checkpoints/best_model.pth",
                        help="Path to the checkpoint to evaluate")
    parser.add_argument("--output-dir", default="reports",
                        help="Directory for figures, JSON and Markdown reports")
    parser.add_argument("--dpi", type=int, default=300,
                        help="Figure resolution in dots per inch")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override evaluation batch size")
    parser.add_argument("--device", default=None,
                        help="Override device (e.g. cpu, cuda)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        logging.getLogger(__name__).error("Checkpoint not found: %s", checkpoint_path)
        sys.exit(1)

    device = None
    if args.device:
        device = torch.device(args.device)

    metrics = run_evaluation(
        checkpoint_path=checkpoint_path,
        output_dir=args.output_dir,
        dpi=args.dpi,
        batch_size=args.batch_size,
        device=device,
    )

    print("\n" + "=" * 50)
    print("  EVALUATION COMPLETE")
    print("=" * 50)
    print(f"  Checkpoint:      {checkpoint_path}")
    print(f"  Device:          {device or config.device}")
    print(f"  Output:          {args.output_dir}")
    print(f"  Top-1 Accuracy:  {metrics['top1_acc']:.4f}")
    print(f"  Top-3 Accuracy:  {metrics['top3_acc']:.4f}")
    print(f"  Balanced Acc:    {metrics['balanced_acc']:.4f}")
    print(f"  Cohen Kappa:     {metrics['cohen_kappa']:.4f}")
    print(f"  MCC:             {metrics['mcc']:.4f}")
    print(f"  ECE:             {metrics['ece']:.4f}")
    print(f"  NLL:             {metrics['nll']:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
