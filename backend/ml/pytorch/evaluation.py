"""Post-training evaluation pipeline.

Generates publication-quality evaluation artifacts from a trained checkpoint:

    reports/figures/*.png            high-resolution figures (300 dpi)
    reports/json/evaluation_report.json
    reports/markdown/evaluation_report.md

Metrics computed: top-1 / top-3 accuracy, balanced accuracy, Cohen Kappa,
Matthews Correlation Coefficient, macro / weighted precision-recall-F1,
per-class accuracy, Expected Calibration Error, Negative Log Likelihood,
confusion matrices (raw + normalized), and class distribution summaries.

CLI entry point: ``python scripts/evaluate.py``.
"""

from __future__ import annotations

import heapq
import json
import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.pytorch.config import config
from ml.pytorch.dataset import create_dataloaders, unpack_batch
from ml.pytorch.evaluate import _compute_ece
from ml.pytorch.model import build_model

logger = logging.getLogger(__name__)

MISCLASSIFIED_TOPK = 50
ECE_BINS = 15


# ---------------------------------------------------------------------------
# Plot style
# ---------------------------------------------------------------------------

def configure_plot_style(dpi: int = 300) -> None:
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": dpi,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "legend.frameon": False,
    })


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(str(path))
    plt.close(fig)
    logger.info("Saved figure: %s", path)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EvalOutput:
    probs: np.ndarray
    labels: np.ndarray
    preds: np.ndarray
    paths: list[str]
    misclassified: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class CalibrationData:
    ece: float
    bin_accs: list[float]
    bin_confs: list[float]
    bin_counts: list[int]
    bin_edges: list[float]


# ---------------------------------------------------------------------------
# Model evaluator
# ---------------------------------------------------------------------------

class ModelEvaluator:
    """Loads a checkpoint and produces softmax probabilities over the test set."""

    def __init__(self, checkpoint_path: str | Path, device: torch.device | None = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device or torch.device(config.device)
        self.model: nn.Module = build_model().to(self.device)
        checkpoint = torch.load(
            str(self.checkpoint_path), map_location=self.device, weights_only=False,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        logger.info("Loaded checkpoint: %s", self.checkpoint_path)

    def run(self, loader: DataLoader, top_k_misclassified: int = MISCLASSIFIED_TOPK) -> EvalOutput:
        all_probs: list[np.ndarray] = []
        all_preds: list[np.ndarray] = []
        all_labels: list[int] = []
        all_paths: list[str] = []
        heap: list[tuple[float, int, str, int, int, np.ndarray]] = []
        offset = 0

        with torch.no_grad():
            for batch in tqdm(loader, desc="Evaluating", unit="batch", leave=False):
                images, labels, _ = unpack_batch(batch)
                images = images.to(self.device)
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                preds = np.argmax(probs, axis=1)
                labels_np = np.asarray(labels.numpy(), dtype=np.int64)
                batch_images = self._denormalize(images)

                for i in range(labels_np.shape[0]):
                    global_idx = offset + i
                    path = str(loader.dataset.samples[global_idx][0])
                    all_paths.append(path)
                    if preds[i] != labels_np[i]:
                        confidence = float(probs[i, preds[i]])
                        entry = (
                            confidence, global_idx, path,
                            int(labels_np[i]), int(preds[i]), batch_images[i],
                        )
                        if len(heap) < top_k_misclassified:
                            heapq.heappush(heap, entry)
                        elif confidence > heap[0][0]:
                            heapq.heapreplace(heap, entry)

                all_probs.append(probs)
                all_preds.append(preds)
                all_labels.extend(labels_np.tolist())
                offset += labels_np.shape[0]

        probs = np.concatenate(all_probs, axis=0)
        preds = np.concatenate(all_preds, axis=0)
        labels = np.asarray(all_labels, dtype=np.int64)

        misclassified = sorted(
            (
                {"confidence": c, "path": p, "true": t, "pred": pr, "image": img}
                for c, _, p, t, pr, img in heap
            ),
            key=lambda d: d["confidence"],
            reverse=True,
        )

        return EvalOutput(probs=probs, labels=labels, preds=preds,
                          paths=all_paths, misclassified=misclassified)

    @staticmethod
    def _denormalize(images: torch.Tensor) -> np.ndarray:
        tensors = images.detach().cpu().float()
        mean = torch.tensor(config.mean).view(1, 3, 1, 1)
        std = torch.tensor(config.std).view(1, 3, 1, 1)
        tensors = tensors * std + mean
        tensors = tensors.clamp(0.0, 1.0)
        return tensors.permute(0, 2, 3, 1).numpy()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    class_names: list[str] | None = None,
    n_bins: int = ECE_BINS,
) -> dict[str, Any]:
    """Compute the full set of classification metrics from model outputs."""
    n_samples = len(labels)
    n_classes = int(probs.shape[1])

    top1_acc = float(accuracy_score(labels, preds))
    ranks = (np.argsort(probs, axis=1)[:, ::-1] == labels[:, None]).argmax(axis=1) + 1
    top3_acc = float(np.mean(ranks <= 3))
    balanced_acc = float(balanced_accuracy_score(labels, preds))
    kappa = float(cohen_kappa_score(labels, preds))
    mcc = float(matthews_corrcoef(labels, preds))

    precision_macro = float(precision_score(labels, preds, average="macro", zero_division=0))
    recall_macro = float(recall_score(labels, preds, average="macro", zero_division=0))
    f1_macro = float(f1_score(labels, preds, average="macro", zero_division=0))
    precision_weighted = float(precision_score(labels, preds, average="weighted", zero_division=0))
    recall_weighted = float(recall_score(labels, preds, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(labels, preds, average="weighted", zero_division=0))

    probs_safe = np.clip(probs, 1e-12, 1.0)
    nll = float(-np.log(probs_safe[np.arange(n_samples), labels]).mean())

    ece, bin_accs, bin_confs, bin_counts, bin_edges = _compute_ece(probs, labels, n_bins)
    calibration = CalibrationData(ece=ece, bin_accs=bin_accs, bin_confs=bin_confs,
                                  bin_counts=bin_counts, bin_edges=bin_edges)

    cm = confusion_matrix(labels, preds, labels=list(range(n_classes)))
    cm_norm = cm.astype(np.float64)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_norm, row_sums, out=np.zeros_like(cm_norm), where=row_sums > 0)

    per_class_prec, per_class_rec, per_class_f1, per_class_support = (
        precision_recall_fscore_support(labels, preds, average=None, zero_division=0,
                                        labels=list(range(n_classes)))
    )
    per_class_acc = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)

    per_class: list[dict[str, Any]] = []
    for i in range(n_classes):
        name = class_names[i] if class_names else str(i)
        per_class.append({
            "class": name,
            "index": i,
            "accuracy": round(float(per_class_acc[i]), 4),
            "precision": round(float(per_class_prec[i]), 4),
            "recall": round(float(per_class_rec[i]), 4),
            "f1": round(float(per_class_f1[i]), 4),
            "support": int(per_class_support[i]),
        })

    return {
        "n_samples": n_samples,
        "n_classes": n_classes,
        "top1_acc": round(top1_acc, 4),
        "top3_acc": round(top3_acc, 4),
        "balanced_acc": round(balanced_acc, 4),
        "cohen_kappa": round(kappa, 4),
        "mcc": round(mcc, 4),
        "precision_macro": round(precision_macro, 4),
        "recall_macro": round(recall_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "precision_weighted": round(precision_weighted, 4),
        "recall_weighted": round(recall_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "nll": round(nll, 4),
        "ece": round(ece, 4),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
        "per_class": per_class,
        "calibration": calibration,
        "class_ranks": ranks,
    }


# ---------------------------------------------------------------------------
# Training history
# ---------------------------------------------------------------------------

def load_training_history(path: str | Path | None = None) -> dict | None:
    path = Path(path) if path else config.output_dir / "training_history.json"
    if not path.exists():
        logger.warning("Training history not found: %s", path)
        return None
    with open(path) as f:
        history = json.load(f)
    logger.info("Loaded training history: %s", path)
    return history


def load_training_metadata(path: str | Path | None = None) -> dict | None:
    path = Path(path) if path else config.output_dir / "training_metadata.json"
    if not path.exists():
        logger.warning("Training metadata not found: %s", path)
        return None
    with open(path) as f:
        return json.load(f)


def _merged_curve(history: dict, key1: str, key2: str) -> list[float]:
    return list(history.get(key1, [])) + list(history.get(key2, []))


# ---------------------------------------------------------------------------
# Plots — confusion matrices
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    path: Path,
    normalized: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(18, 16))
    vmax = 1.0 if normalized else float(matrix.max())
    im = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=vmax)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    mode = "Normalized" if normalized else "Non-Normalized"
    ax.set_title(f"{mode} Confusion Matrix")
    fig.colorbar(im, shrink=0.8)
    save_figure(fig, path)


# ---------------------------------------------------------------------------
# Plots — per-class metrics
# ---------------------------------------------------------------------------

def plot_precision_recall_per_class(
    per_class: list[dict[str, Any]],
    path: Path,
) -> None:
    ordered = sorted(per_class, key=lambda d: d["f1"], reverse=True)
    names = [d["class"] for d in ordered]
    x = np.arange(len(ordered))
    precision = [d["precision"] for d in ordered]
    recall = [d["recall"] for d in ordered]

    fig, ax = plt.subplots(figsize=(16, 9))
    width = 0.38
    ax.bar(x - width / 2, precision, width, label="Precision", color="#1f77b4")
    ax.bar(x + width / 2, recall, width, label="Recall", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_xlabel("Class")
    ax.set_title("Per-Class Precision and Recall (sorted by F1)")
    ax.legend(loc="upper right")
    save_figure(fig, path)


# ---------------------------------------------------------------------------
# Plots — training curves
# ---------------------------------------------------------------------------

def plot_accuracy_curve(history: dict, path: Path) -> None:
    train_acc = _merged_curve(history, "stage1_train_acc", "stage2_train_acc")
    val_acc = _merged_curve(history, "stage1_val_acc", "stage2_val_acc")
    if not train_acc:
        return
    x = np.arange(len(train_acc))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, train_acc, label="Train accuracy", color="#1f77b4")
    ax.plot(x, val_acc, label="Validation accuracy", color="#d62728")
    ax.axvline(len(history.get("stage1_train_acc", [])), color="grey",
               linestyle="--", alpha=0.7, label="Stage 1 → 2")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Training and Validation Accuracy")
    ax.legend()
    save_figure(fig, path)


def plot_loss_curve(history: dict, path: Path) -> None:
    train_loss = _merged_curve(history, "stage1_train_loss", "stage2_train_loss")
    val_loss = _merged_curve(history, "stage1_val_loss", "stage2_val_loss")
    if not train_loss:
        return
    x = np.arange(len(train_loss))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, train_loss, label="Train loss", color="#1f77b4")
    ax.plot(x, val_loss, label="Validation loss", color="#d62728")
    ax.axvline(len(history.get("stage1_train_loss", [])), color="grey",
               linestyle="--", alpha=0.7, label="Stage 1 → 2")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training and Validation Loss")
    ax.legend()
    save_figure(fig, path)


def plot_lr_schedule(history: dict, path: Path) -> None:
    lrs = history.get("lr", [])
    if not lrs:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(np.arange(len(lrs)), lrs, color="#2ca02c")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate (log scale)")
    ax.set_title("Learning Rate Schedule")
    save_figure(fig, path)


def plot_generalization_gap(history: dict, path: Path) -> None:
    gaps = history.get("gen_gap", [])
    if not gaps:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(gaps))
    ax.bar(x, gaps, color="#9467bd", alpha=0.8, width=1.0)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train accuracy − Validation accuracy")
    ax.set_title("Generalization Gap")
    save_figure(fig, path)


def generate_training_curves(history: dict | None, figures_dir: Path) -> None:
    if not history:
        logger.warning("Skipping training curves: no history available")
        return
    plot_accuracy_curve(history, figures_dir / "accuracy_curve.png")
    plot_loss_curve(history, figures_dir / "loss_curve.png")
    plot_lr_schedule(history, figures_dir / "lr_schedule.png")
    plot_generalization_gap(history, figures_dir / "generalization_gap.png")


# ---------------------------------------------------------------------------
# Plots — confidence analysis
# ---------------------------------------------------------------------------

def plot_confidence_histogram(
    confidences: np.ndarray,
    path: Path,
    title: str,
    color: str,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(confidences, bins=50, range=(0.0, 1.0), color=color, alpha=0.85)
    if confidences.size:
        ax.axvline(np.mean(confidences), color="black", linestyle="--",
                   label=f"Mean: {np.mean(confidences):.3f}")
        ax.legend()
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Number of predictions")
    ax.set_title(title)
    save_figure(fig, path)


def plot_prediction_confidence_histogram(
    confidences: np.ndarray,
    correct_mask: np.ndarray,
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    bins = np.linspace(0.0, 1.0, 51)
    ax.hist(confidences[correct_mask], bins=bins, alpha=0.6,
            label="Correct predictions", color="#2ca02c")
    ax.hist(confidences[~correct_mask], bins=bins, alpha=0.6,
            label="Incorrect predictions", color="#d62728")
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Number of predictions")
    ax.set_title("Prediction Confidence: Correct vs Incorrect")
    ax.legend()
    save_figure(fig, path)


def plot_calibration_curve(calibration: CalibrationData, path: Path) -> None:
    bin_centers = [e + 0.5 / len(calibration.bin_edges) for e in calibration.bin_edges]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot(bin_centers, calibration.bin_accs, "s-", color="#1f77b4",
            label="Bin accuracy")
    ax.plot(bin_centers, calibration.bin_confs, "o-", color="#ff7f0e",
            label="Bin confidence")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect calibration")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy / Confidence")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"Calibration Curve (Reliability Diagram, ECE={calibration.ece:.4f})")
    ax.legend(loc="upper left")
    ax2 = ax.twinx()
    ax2.bar(bin_centers, calibration.bin_counts, alpha=0.15,
            color="grey", width=0.9 / len(calibration.bin_edges))
    ax2.set_ylabel("Sample count")
    ax2.grid(False)
    save_figure(fig, path)


def plot_top3_distribution(
    ranks: np.ndarray,
    path: Path,
    n_ranks: int = 10,
) -> None:
    top1 = float(np.mean(ranks <= 1))
    top3 = float(np.mean(ranks <= 3))
    fig, ax = plt.subplots(figsize=(9, 6))
    counts = [(ranks == r).sum() for r in range(1, n_ranks + 1)]
    ax.bar(range(1, n_ranks + 1), counts, color="#1f77b4", alpha=0.85,
           label="Samples with ground truth at rank r")
    cumulative = np.cumsum(counts) / len(ranks)
    ax.plot(range(1, n_ranks + 1), cumulative * len(ranks),
            "o-", color="#d62728", label="Cumulative (top-k coverage)")
    for r in (1, 3, 5):
        if r <= n_ranks:
            ax.axvline(r, color="grey", linestyle="--", alpha=0.5)
    ax.set_xlabel("Rank of ground-truth class")
    ax.set_ylabel("Number of samples")
    ax.set_title(f"Top-k Accuracy Distribution (Top-1: {top1:.3f}, Top-3: {top3:.3f})")
    ax.legend()
    save_figure(fig, path)


def generate_confidence_analysis(
    probs: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    calibration: CalibrationData,
    figures_dir: Path,
) -> None:
    confidences = probs[np.arange(len(labels)), preds]
    correct_mask = preds == labels
    plot_confidence_histogram(confidences, figures_dir / "confidence_distribution.png",
                              "Prediction Confidence Distribution (all predictions)", "#1f77b4")
    plot_confidence_histogram(confidences[correct_mask],
                              figures_dir / "correct_confidence_histogram.png",
                              "Confidence of Correct Predictions", "#2ca02c")
    plot_confidence_histogram(confidences[~correct_mask],
                              figures_dir / "incorrect_confidence_histogram.png",
                              "Confidence of Incorrect Predictions", "#d62728")
    plot_prediction_confidence_histogram(confidences, correct_mask,
                                         figures_dir / "prediction_confidence_histogram.png")
    plot_calibration_curve(calibration, figures_dir / "calibration_curve.png")


# ---------------------------------------------------------------------------
# Plots — misclassified examples
# ---------------------------------------------------------------------------

def plot_misclassified_grid(
    entries: list[dict[str, Any]],
    class_names: list[str],
    path: Path,
    title: str,
    max_cols: int = 5,
) -> None:
    if not entries:
        logger.warning("No misclassified entries to plot")
        return
    n = len(entries)
    cols = min(max_cols, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2))
    for idx, entry in enumerate(entries):
        ax = axes.flatten()[idx]
        ax.imshow(entry["image"])
        ax.set_title(
            f"T: {class_names[entry['true']]}\n"
            f"P: {class_names[entry['pred']]} ({entry['confidence']:.2f})",
            fontsize=7,
        )
        ax.axis("off")
    for idx in range(n, rows * cols):
        axes.flatten()[idx].axis("off")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(str(path))
    plt.close(fig)
    logger.info("Saved figure: %s (%d samples)", path, n)


def generate_misclassified_analysis(
    entries: list[dict[str, Any]],
    class_names: list[str],
    figures_dir: Path,
) -> None:
    plot_misclassified_grid(
        entries, class_names, figures_dir / "misclassified_grid.png",
        f"Top-{len(entries)} Most Confident Wrong Predictions", max_cols=5,
    )
    plot_misclassified_grid(
        entries[:16], class_names, figures_dir / "misclassified_examples.png",
        "Misclassified Examples (Ground Truth vs Prediction)", max_cols=4,
    )


# ---------------------------------------------------------------------------
# Dataset statistics
# ---------------------------------------------------------------------------

def load_class_names() -> list[str]:
    meta_path = config.processed_dir / "feature_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Class metadata not found: {meta_path}")
    with open(meta_path) as f:
        return json.load(f)["breeds"]


def dataset_class_counts(class_names: list[str]) -> dict[str, int]:
    labels_path = config.processed_dir / "labels.npy"
    if not labels_path.exists():
        logger.warning("labels.npy not found: %s", labels_path)
        return {}
    labels = np.load(str(labels_path))
    counts = np.bincount(labels, minlength=len(class_names))
    return {name: int(counts[i]) for i, name in enumerate(class_names)}


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def build_report(
    checkpoint_path: str | Path,
    class_names: list[str],
    output: EvalOutput,
    metrics: dict[str, Any],
    dataset_counts: dict[str, int],
    training_metadata: dict | None,
    history: dict | None,
) -> dict[str, Any]:
    test_counts = Counter(output.labels.tolist())
    test_distribution = {class_names[i]: test_counts[i] for i in range(len(class_names))}

    per_class_metrics = metrics["per_class"]
    worst = sorted(per_class_metrics, key=lambda d: d["accuracy"])[:5]
    best = sorted(per_class_metrics, key=lambda d: d["accuracy"], reverse=True)[:5]

    cm = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    confused_pairs: list[dict[str, Any]] = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                confused_pairs.append({
                    "true": class_names[i], "pred": class_names[j], "count": int(cm[i, j]),
                })
    confused_pairs.sort(key=lambda d: d["count"], reverse=True)

    validation_metrics: dict[str, Any] = {}
    if training_metadata:
        validation_metrics = {
            key: training_metadata[key]
            for key in ("best_val_acc", "final_train_acc", "final_val_acc",
                        "generalization_gap")
            if key in training_metadata
        }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint_path),
        "model_name": training_metadata.get("model_name", config.model_name) if training_metadata else config.model_name,
        "dataset_statistics": {
            "n_classes": len(class_names),
            "n_test": int(output.labels.shape[0]),
            "samples_per_class": dataset_counts,
            "test_distribution": test_distribution,
        },
        "training_metadata": training_metadata or {},
        "validation_metrics": validation_metrics,
        "test_metrics": {
            key: metrics[key]
            for key in ("top1_acc", "top3_acc", "balanced_acc", "cohen_kappa",
                        "mcc", "precision_macro", "recall_macro", "f1_macro",
                        "precision_weighted", "recall_weighted", "f1_weighted",
                        "ece", "nll", "n_samples", "n_classes")
        },
        "per_class_metrics": per_class_metrics,
        "calibration_metrics": {
            "ece": metrics["ece"],
            "nll": metrics["nll"],
            "n_bins": ECE_BINS,
            "bin_accuracies": metrics["calibration"].bin_accs,
            "bin_confidences": metrics["calibration"].bin_confs,
            "bin_counts": metrics["calibration"].bin_counts,
        },
        "confusion_matrix": metrics["confusion_matrix"],
        "confusion_matrix_normalized": metrics["confusion_matrix_normalized"],
        "confusion_matrix_summary": {
            "total_correct": int(np.trace(cm)),
            "total_wrong": int(cm.sum() - np.trace(cm)),
            "n_classes": int(cm.shape[0]),
            "most_confused_pairs": confused_pairs[:10],
        },
        "worst_classes": worst,
        "best_classes": best,
        "misclassified_examples": [
            {"path": e["path"], "true": class_names[e["true"]],
             "pred": class_names[e["pred"]], "confidence": round(e["confidence"], 4)}
            for e in output.misclassified[:10]
        ],
        "training_curve_epochs": (
            {
                "stage1_epochs": len(history.get("stage1_train_loss", [])),
                "stage2_epochs": len(history.get("stage2_train_loss", [])),
            }
            if history else {}
        ),
    }


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def render_markdown_report(report: dict[str, Any], figure_files: list[str]) -> str:
    m = report["test_metrics"]
    lines: list[str] = [
        "# Model Evaluation Report",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Checkpoint: `{report['checkpoint']}`",
        f"- Model: `{report['model_name']}`",
        "",
        "## 1. Test Metrics",
        "",
        _md_table(
            ["Metric", "Value"],
            [
                ["Top-1 Accuracy", f"{m['top1_acc']:.4f}"],
                ["Top-3 Accuracy", f"{m['top3_acc']:.4f}"],
                ["Balanced Accuracy", f"{m['balanced_acc']:.4f}"],
                ["Cohen Kappa", f"{m['cohen_kappa']:.4f}"],
                ["MCC", f"{m['mcc']:.4f}"],
                ["Precision (macro)", f"{m['precision_macro']:.4f}"],
                ["Recall (macro)", f"{m['recall_macro']:.4f}"],
                ["F1 (macro)", f"{m['f1_macro']:.4f}"],
                ["Precision (weighted)", f"{m['precision_weighted']:.4f}"],
                ["Recall (weighted)", f"{m['recall_weighted']:.4f}"],
                ["F1 (weighted)", f"{m['f1_weighted']:.4f}"],
                ["ECE", f"{m['ece']:.4f}"],
                ["NLL", f"{m['nll']:.4f}"],
                ["Samples", m["n_samples"]],
            ],
        ),
        "",
        "## 2. Dataset Statistics",
        "",
        _md_table(
            ["Statistic", "Value"],
            [
                ["Classes", report["dataset_statistics"]["n_classes"]],
                ["Test samples", report["dataset_statistics"]["n_test"]],
            ],
        ),
        "",
        "### Class Distribution (full dataset)",
        "",
        _md_table(
            ["Class", "Samples"],
            [[name, count] for name, count in
             report["dataset_statistics"]["samples_per_class"].items()],
        ),
        "",
        "## 3. Validation Metrics (from training)",
        "",
        (
            _md_table(["Metric", "Value"],
                      [[k, v] for k, v in report["validation_metrics"].items()])
            if report["validation_metrics"]
            else "_No validation metadata recorded._"
        ),
        "",
        "## 4. Calibration Metrics",
        "",
        _md_table(
            ["Metric", "Value"],
            [
                ["ECE", f"{report['calibration_metrics']['ece']:.4f}"],
                ["NLL", f"{report['calibration_metrics']['nll']:.4f}"],
                ["Bins", report["calibration_metrics"]["n_bins"]],
            ],
        ),
        "",
        "## 5. Per-Class Metrics",
        "",
        _md_table(
            ["Class", "Accuracy", "Precision", "Recall", "F1", "Support"],
            [
                [d["class"], d["accuracy"], d["precision"], d["recall"], d["f1"], d["support"]]
                for d in report["per_class_metrics"]
            ],
        ),
        "",
        "## 6. Confusion Matrix Summary",
        "",
        _md_table(
            ["Statistic", "Value"],
            [
                ["Correct predictions", report["confusion_matrix_summary"]["total_correct"]],
                ["Wrong predictions", report["confusion_matrix_summary"]["total_wrong"]],
            ],
        ),
        "",
        "### Most Confused Pairs",
        "",
        (
            _md_table(
                ["True class", "Predicted class", "Count"],
                [[p["true"], p["pred"], p["count"]]
                 for p in report["confusion_matrix_summary"]["most_confused_pairs"]],
            )
            if report["confusion_matrix_summary"]["most_confused_pairs"]
            else "_None._"
        ),
        "",
        "## 7. Worst Classes",
        "",
        _md_table(
            ["Class", "Accuracy", "Precision", "Recall", "F1", "Support"],
            [[d["class"], d["accuracy"], d["precision"], d["recall"], d["f1"], d["support"]]
             for d in report["worst_classes"]],
        ),
        "",
        "## 8. Best Classes",
        "",
        _md_table(
            ["Class", "Accuracy", "Precision", "Recall", "F1", "Support"],
            [[d["class"], d["accuracy"], d["precision"], d["recall"], d["f1"], d["support"]]
             for d in report["best_classes"]],
        ),
        "",
        "## 9. Misclassified Examples",
        "",
        _md_table(
            ["Image", "Ground truth", "Predicted", "Confidence"],
            [
                [e["path"], e["true"], e["pred"], f"{e['confidence']:.4f}"]
                for e in report["misclassified_examples"]
            ],
        ),
        "",
        "## 10. Figures",
        "",
        "\n".join(f"- `{name}`" for name in sorted(figure_files)),
        "",
    ]
    return "\n".join(lines)


def write_reports(report: dict[str, Any], json_dir: Path, markdown_dir: Path) -> None:
    json_path = json_dir / "evaluation_report.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info("Saved report: %s", json_path)

    figure_files = [p.name for p in sorted((json_dir.parent / "figures").glob("*.png"))]
    markdown_path = markdown_dir / "evaluation_report.md"
    with open(markdown_path, "w") as f:
        f.write(render_markdown_report(report, figure_files))
    logger.info("Saved report: %s", markdown_path)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_evaluation(
    checkpoint_path: str | Path = "ml/pytorch/checkpoints/best_model.pth",
    output_dir: str | Path = "reports",
    dpi: int = 300,
    batch_size: int | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    json_dir = output_dir / "json"
    markdown_dir = output_dir / "markdown"
    for directory in (figures_dir, json_dir, markdown_dir):
        directory.mkdir(parents=True, exist_ok=True)

    configure_plot_style(dpi)
    device = device or torch.device(config.device)

    logger.info("Starting evaluation: checkpoint=%s output=%s dpi=%d",
                checkpoint_path, output_dir, dpi)

    class_names = load_class_names()
    _, _, test_loader, _ = create_dataloaders(config.data_dir, batch_size=batch_size,
                                              use_mixup_cutmix=False)
    logger.info("Test samples: %d", len(test_loader.dataset))

    evaluator = ModelEvaluator(checkpoint_path, device)
    output = evaluator.run(test_loader)

    metrics = compute_metrics(output.probs, output.labels, output.preds, class_names)
    logger.info(
        "Test metrics — top1=%.4f top3=%.4f kappa=%.4f mcc=%.4f balanced=%.4f ece=%.4f nll=%.4f",
        metrics["top1_acc"], metrics["top3_acc"], metrics["cohen_kappa"],
        metrics["mcc"], metrics["balanced_acc"], metrics["ece"], metrics["nll"],
    )

    plot_confusion_matrix(np.asarray(metrics["confusion_matrix"]), class_names,
                          figures_dir / "confusion_matrix.png")
    plot_confusion_matrix(np.asarray(metrics["confusion_matrix_normalized"]), class_names,
                          figures_dir / "normalized_confusion_matrix.png", normalized=True)
    plot_precision_recall_per_class(metrics["per_class"],
                                    figures_dir / "precision_recall_per_class.png")
    plot_top3_distribution(metrics["class_ranks"],
                           figures_dir / "top3_accuracy_distribution.png")

    generate_confidence_analysis(output.probs, output.labels, output.preds,
                                 metrics["calibration"], figures_dir)
    generate_misclassified_analysis(output.misclassified, class_names, figures_dir)

    history = load_training_history()
    generate_training_curves(history, figures_dir)
    training_metadata = load_training_metadata()

    report = build_report(checkpoint_path, class_names, output, metrics,
                          dataset_class_counts(class_names),
                          training_metadata, history)
    write_reports(report, json_dir, markdown_dir)

    logger.info("Evaluation complete: %s", output_dir)
    return metrics
