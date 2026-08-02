#!/usr/bin/env python3
"""Train production SVM model.

Trains Linear SVM (C=1) and RBF SVM (C=10, gamma=scale), evaluates
both on a held-out validation set, and auto-selects the best performer.

Usage:
    python scripts/train_svm.py
    python scripts/train_svm.py --output models/v2

For hyperparameter tuning, set USE_GRID_SEARCH = True below.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_app_dir = Path(__file__).resolve().parent.parent
if str(_app_dir) not in sys.path:
    sys.path.insert(0, str(_app_dir))

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, LinearSVC

from app.config.dataset import dataset_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_VIS = True
except ImportError:
    HAS_VIS = False
    logger.warning("matplotlib/seaborn not available — skipping chart output")

OUTPUT_DIR = Path("models")

# ── GridSearch toggle (set True to re-enable exhaustive search) ──────
USE_GRID_SEARCH = False


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train production SVM model")
    p.add_argument("--output", default=None, help="Output directory (default: models/)")
    p.add_argument("--version", default="1.0.0")
    p.add_argument("--test-size", type=float, default=0.15)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _load_label_encoder(processed_dir: Path, n_classes: int) -> LabelEncoder:
    encoder_path = processed_dir / "label_encoder.pkl"
    if encoder_path.is_file():
        le = joblib.load(str(encoder_path))
        logger.info("Loaded label encoder from %s", encoder_path)
        return le
    logger.warning("No label_encoder.pkl found — fitting from data")
    le = LabelEncoder()
    le.fit(np.arange(n_classes))
    return le


def _evaluate(
    model, X_test: np.ndarray, y_test: np.ndarray,
    class_names: list[str],
) -> dict:
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report_str = classification_report(y_test, y_pred, target_names=class_names, zero_division=0)
    conf = confusion_matrix(y_test, y_pred)

    metrics = {
        "accuracy": round(acc, 4),
        "precision_weighted": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "recall_weighted": round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "f1_weighted": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
    }
    return metrics, conf, report_str


def _save_confusion_matrix(conf: np.ndarray, class_names: list[str], path: Path) -> None:
    if not HAS_VIS:
        return
    fig, ax = plt.subplots(figsize=(18, 16))
    sns.heatmap(conf, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=6)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=6)
    fig.tight_layout()
    fig.savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrix: %s", path)


def _write_report(path: Path, model_name: str, n_train: int, n_val: int, n_test: int,
                  n_features: int, n_classes: int, elapsed: float,
                  train_metrics: dict, val_metrics: dict, test_metrics: dict,
                  conf: np.ndarray, class_names: list[str]) -> None:
    lines = [
        "# SVM Training Report",
        "",
        f"**Generated at:** {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Selected Model | {model_name} |",
        f"| Train Samples | {n_train} |",
        f"| Validation Samples | {n_val} |",
        f"| Test Samples | {n_test} |",
        f"| Feature Dimension | {n_features} |",
        f"| Number of Classes | {n_classes} |",
        f"| Training Time | {elapsed:.2f}s |",
    ]
    if test_metrics:
        lines.append(f"| Test Accuracy | {test_metrics.get('accuracy', 'N/A')} |")
        lines.append(f"| Precision (weighted) | {test_metrics.get('precision_weighted', 'N/A')} |")
        lines.append(f"| Recall (weighted) | {test_metrics.get('recall_weighted', 'N/A')} |")
        lines.append(f"| F1 Score (weighted) | {test_metrics.get('f1_weighted', 'N/A')} |")

    lines.extend(["", "## Validation Results", "", "| Metric | Linear SVM | RBF SVM |", "|---|---|---|"])
    if val_metrics:
        for k in ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]:
            lines.append(f"| {k} | {val_metrics.get('linear', {}).get(k, 'N/A')} | {val_metrics.get('rbf', {}).get(k, 'N/A')} |")

    lines.extend(["", "## Per-Class Support", "", "| Class | Support |", "|---|---|"])
    row_sums = conf.sum(axis=1)
    for name, count in zip(class_names, row_sums):
        lines.append(f"| {name} | {int(count)} |")

    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved training report: %s", path)


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output) if args.output else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = dataset_config.PROCESSED_DIR

    features_path = processed_dir / "features.npy"
    labels_path = processed_dir / "labels.npy"
    metadata_path = processed_dir / "feature_metadata.json"

    for p in [features_path, labels_path, metadata_path]:
        if not p.is_file():
            logger.error("Missing required file: %s", p)
            sys.exit(1)

    with open(metadata_path) as f:
        meta = json.load(f)
    n_samples = meta["n_samples"]
    n_features = meta["n_features"]
    n_classes = meta.get("n_breeds", meta.get("n_classes", 0))
    if not n_classes:
        n_classes = len(meta.get("breeds", []))

    start = time.perf_counter()

    # ── 1. Load labels ────────────────────────────────────────────────
    y = np.load(str(labels_path), allow_pickle=True).astype(np.intp)
    le = _load_label_encoder(processed_dir, n_classes)
    logger.info("[1/7] Loaded labels: %d samples, %d features, %d classes", n_samples, n_features, n_classes)

    # ── 2. Split indices ──────────────────────────────────────────────
    idx = np.arange(n_samples)
    idx_temp, idx_test, y_temp, y_test = train_test_split(
        idx, y, test_size=args.test_size, random_state=args.seed, stratify=y,
    )
    val_frac = args.val_size / (1 - args.test_size)
    idx_train, idx_val, y_train, y_val = train_test_split(
        idx_temp, y_temp, test_size=val_frac, random_state=args.seed, stratify=y_temp,
    )
    n_train, n_val, n_test = len(idx_train), len(idx_val), len(idx_test)
    del idx, idx_temp, y

    # ── 3. Materialize feature splits from memmap ─────────────────────
    logger.info("[2/7] Loading feature data from memmap...")
    X_all = np.memmap(str(features_path), dtype=np.float32, mode="r", shape=(n_samples, n_features))
    X_train = np.array(X_all[idx_train], dtype=np.float32)
    X_val = np.array(X_all[idx_val], dtype=np.float32)
    X_test = np.array(X_all[idx_test], dtype=np.float32)
    del X_all, idx_train, idx_val, idx_test
    gc.collect()
    logger.info("[2/7] Feature splits loaded: %d / %d / %d", n_train, n_val, n_test)

    # ── 4. Scale ───────────────────────────────────────────────────────
    logger.info("[3/7] Fitting StandardScaler...")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    del X_train, X_val, X_test
    gc.collect()
    logger.info("[3/7] StandardScaler applied")

    # ── 5. Train models ───────────────────────────────────────────────
    models = {}
    val_metrics = {}

    # Linear SVM
    logger.info("[4/7] Training Linear SVM (C=1)...")
    linear = LinearSVC(C=1.0, random_state=args.seed, dual="auto", max_iter=5000)
    linear.fit(X_train_s, y_train)
    linear_val_pred = linear.predict(X_val_s)
    linear_val_acc = accuracy_score(y_val, linear_val_pred)
    models["linear"] = linear
    val_metrics["linear"] = {"accuracy": round(linear_val_acc, 4)}
    logger.info("[4/7] Linear SVM done — val accuracy: %.4f", linear_val_acc)

    # RBF SVM
    logger.info("[5/7] Training RBF SVM (C=10, gamma=scale)...")
    rbf = SVC(C=10.0, gamma="scale", kernel="rbf", random_state=args.seed, max_iter=5000)
    rbf.fit(X_train_s, y_train)
    rbf_val_pred = rbf.predict(X_val_s)
    rbf_val_acc = accuracy_score(y_val, rbf_val_pred)
    models["rbf"] = rbf
    val_metrics["rbf"] = {"accuracy": round(rbf_val_acc, 4)}
    logger.info("[5/7] RBF SVM done — val accuracy: %.4f", rbf_val_acc)

    # Select best
    best_name = "linear" if linear_val_acc >= rbf_val_acc else "rbf"
    model = models[best_name]
    logger.info("[6/7] Best model: %s (acc: %.4f vs %.4f)", best_name, linear_val_acc, rbf_val_acc)

    # ── 6. Evaluate on test set ────────────────────────────────────────
    test_metrics, conf, report_str = _evaluate(model, X_test_s, y_test, le.classes_.tolist())
    logger.info("[6/7] Test accuracy: %.4f | F1: %.4f", test_metrics["accuracy"], test_metrics["f1_weighted"])

    elapsed = time.perf_counter() - start

    # ── 7. Save artifacts ──────────────────────────────────────────────
    logger.info("[7/7] Saving artifacts...")
    joblib.dump(model, str(output_dir / "svm_model.pkl"))
    joblib.dump(scaler, str(output_dir / "scaler.pkl"))
    joblib.dump(le, str(output_dir / "label_encoder.pkl"))

    feature_meta_path = processed_dir / "feature_metadata.json"
    feature_metadata = {}
    if feature_meta_path.is_file():
        with open(feature_meta_path) as f:
            feature_metadata = json.load(f)

    metadata = {
        "version": args.version,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "training_time_seconds": round(elapsed, 2),
        "selected_model": best_name,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "n_features": n_features,
        "n_classes": len(le.classes_),
        "classes": le.classes_.tolist(),
        "models": {
            "linear": {"params": {"C": 1.0, "kernel": "linear"}, "val_accuracy": round(linear_val_acc, 4)},
            "rbf": {"params": {"C": 10.0, "gamma": "scale", "kernel": "rbf"}, "val_accuracy": round(rbf_val_acc, 4)},
        },
        "config": {
            "test_size": args.test_size,
            "val_size": args.val_size,
            "random_state": args.seed,
        },
        "metrics": test_metrics,
        "class_report": report_str,
        "feature_metadata": feature_metadata,
    }
    with open(output_dir / "training_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    model_metrics = {**test_metrics, "selected_model": best_name,
                     "linear_val_acc": round(linear_val_acc, 4), "rbf_val_acc": round(rbf_val_acc, 4)}
    with open(output_dir / "model_metrics.json", "w") as f:
        json.dump(model_metrics, f, indent=2)

    conf_path = output_dir / "confusion_matrix.png"
    _save_confusion_matrix(conf, le.classes_.tolist(), conf_path)

    _write_report(
        output_dir / "training_report.md",
        best_name, n_train, n_val, n_test, n_features, len(le.classes_),
        elapsed, None, val_metrics, test_metrics, conf, le.classes_.tolist(),
    )

    logger.info("[7/7] Artifacts saved to %s", output_dir.resolve())

    print()
    print("=" * 60)
    print("  SVM Training Complete")
    print("=" * 60)
    print(f"  Best model:        {best_name}")
    print(f"  Val accuracy:      linear={linear_val_acc:.4f}  rbf={rbf_val_acc:.4f}")
    print(f"  Test accuracy:     {test_metrics['accuracy']:.4f}")
    print(f"  Precision (w):     {test_metrics['precision_weighted']:.4f}")
    print(f"  Recall (w):        {test_metrics['recall_weighted']:.4f}")
    print(f"  F1 (w):            {test_metrics['f1_weighted']:.4f}")
    print(f"  Time:              {elapsed:.1f}s")
    print(f"  Output:            {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
