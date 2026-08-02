from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
    auc,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.pytorch.config import config
from ml.pytorch.dataset import create_dataloaders, unpack_batch
from ml.pytorch.model import build_model

logger = logging.getLogger("ml.pytorch.evaluate")


# ---------------------------------------------------------------------------
# ECE — Expected Calibration Error
# ---------------------------------------------------------------------------

def _compute_ece(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15,
) -> tuple[float, list[float], list[float], list[float], list[float]]:
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    confidences = np.max(probs, axis=1)
    predicted = np.argmax(probs, axis=1)
    accuracies = (predicted == labels).astype(float)
    ece = 0.0
    bin_accs, bin_confs, bin_counts = [], [], []
    for bl, bu in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bl) & (confidences <= bu)
        count = np.sum(in_bin)
        bin_counts.append(count)
        if count > 0:
            bin_acc = np.mean(accuracies[in_bin])
            bin_conf = np.mean(confidences[in_bin])
            ece += np.abs(bin_conf - bin_acc) * count / len(labels)
            bin_accs.append(bin_acc)
            bin_confs.append(bin_conf)
        else:
            bin_accs.append(0.0)
            bin_confs.append(0.0)
    return ece, bin_accs, bin_confs, bin_counts, [bl for bl in bin_lowers]


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    checkpoint_path: str | Path,
    test_loader: DataLoader | None = None,
    num_classes: int = 37,
    class_names: list[str] | None = None,
    output_dir: str | Path | None = None,
    device: torch.device | None = None,
) -> dict:
    if device is None:
        device = torch.device(config.device)

    if test_loader is None:
        _, _, test_loader, _ = create_dataloaders(config.data_dir, use_mixup_cutmix=False)
        logger.info("Created test loader (%d samples)", len(test_loader.dataset))

    model = build_model().to(device)
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info("Loaded checkpoint: %s", checkpoint_path)

    if class_names is None:
        meta_path = config.processed_dir / "feature_metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                class_names = json.load(f)["breeds"]

    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)

    all_probs: list[np.ndarray] = []
    all_preds: list[int] = []
    all_labels: list[int] = []
    test_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            images, labels, _ = unpack_batch(batch)
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item() * images.size(0)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)
    preds = np.concatenate(all_preds, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    test_loss /= len(test_loader.dataset)
    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, average="weighted", zero_division=0)
    rec = recall_score(labels, preds, average="weighted", zero_division=0)
    f1 = f1_score(labels, preds, average="weighted", zero_division=0)

    # Top-3 accuracy
    top3 = np.mean([labels[i] in np.argsort(probs[i])[-3:] for i in range(len(labels))])

    # Per-class accuracy
    per_class_acc = {}
    cm = confusion_matrix(labels, preds)
    for i in range(num_classes):
        total = np.sum(cm[i, :])
        correct = cm[i, i]
        per_class_acc[i] = (int(correct) / int(total)) if total > 0 else 0.0

    # Confused pairs
    confused: list[tuple[int, int, int]] = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                confused.append((int(cm[i, j]), i, j))
    confused.sort(reverse=True)

    # ECE
    ece, bin_accs, bin_confs, bin_counts, bin_edges = _compute_ece(probs, labels)

    results = {
        "test_loss": round(float(test_loss), 4),
        "test_acc": round(float(acc), 4),
        "test_precision": round(float(prec), 4),
        "test_recall": round(float(rec), 4),
        "test_f1": round(float(f1), 4),
        "top3_acc": round(float(top3), 4),
        "ece": round(float(ece), 4),
        "num_classes": num_classes,
        "n_samples": len(labels),
        "per_class_accuracy": per_class_acc,
    }

    logger.info(
        "Test — loss=%.4f acc=%.4f top3=%.4f prec=%.4f rec=%.4f f1=%.4f ece=%.4f",
        test_loss, acc, top3, prec, rec, f1, ece,
    )

    # Classification report
    if class_names:
        report = classification_report(
            labels, preds,
            target_names=class_names[:num_classes],
            zero_division=0, digits=4,
        )
        logger.info("Classification report:\n%s", report)
        results["classification_report"] = report

    # Top misclassifications
    top_confused = confused[:15]
    results["top_confused_pairs"] = [
        {"count": c, "true": int(t), "pred": int(p)}
        for c, t, p in top_confused
    ]
    if class_names:
        results["top_confused_names"] = [
            {"count": c, "true": class_names[t], "pred": class_names[p]}
            for c, t, p in top_confused
        ]

    if output_dir:
        _generate_visualizations(
            probs=probs, labels=labels, preds=preds,
            class_names=class_names, num_classes=num_classes,
            output_dir=Path(output_dir), cm=cm,
            bin_accs=bin_accs, bin_confs=bin_confs,
            bin_counts=bin_counts, bin_edges=bin_edges,
            ece=ece,
        )

    return results


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def _generate_visualizations(
    probs: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    class_names: list[str] | None,
    num_classes: int,
    output_dir: Path,
    cm: np.ndarray,
    bin_accs: list[float],
    bin_confs: list[float],
    bin_counts: list[float],
    bin_edges: list[float],
    ece: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    names = class_names or [str(i) for i in range(num_classes)]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(20, 18))
    norm_cm = cm.astype(np.float32) / (cm.sum(axis=1, keepdims=True) + 1e-12)
    im = ax.imshow(norm_cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Normalized Confusion Matrix (test acc: {accuracy_score(labels, preds):.3f})")
    fig.colorbar(im, shrink=0.8)
    plt.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Per-class accuracy
    per_class = [cm[i, i] / max(cm[i].sum(), 1) for i in range(num_classes)]
    sorted_idx = np.argsort(per_class)[::-1]
    fig, ax = plt.subplots(figsize=(16, 8))
    bars = ax.bar(range(num_classes), [per_class[i] for i in sorted_idx], color=colors)
    ax.set_xticks(range(num_classes))
    ax.set_xticklabels([names[i] for i in sorted_idx], rotation=90, fontsize=6)
    ax.axhline(0.5, color="red", linestyle="--", alpha=0.5, label="50%")
    ax.set_ylabel("Accuracy")
    ax.set_title("Per-Class Accuracy (sorted)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_dir / "per_class_accuracy.png", dpi=150)
    plt.close(fig)

    # ROC curves (one-vs-rest for top 10 classes by support)
    top_classes = np.argsort(np.bincount(labels, minlength=num_classes))[::-1][:10]
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, cls in enumerate(top_classes):
        y_true = (labels == cls).astype(int)
        fpr, tpr, _ = roc_curve(y_true, probs[:, cls])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i % len(colors)],
                label=f"{names[cls]} (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (top 10 classes)")
    ax.legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(output_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    # PR curves (top 10 classes)
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, cls in enumerate(top_classes):
        y_true = (labels == cls).astype(int)
        p, r, _ = precision_recall_curve(y_true, probs[:, cls])
        ax.plot(r, p, color=colors[i % len(colors)], label=names[cls])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves (top 10 classes)")
    ax.legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(output_dir / "pr_curves.png", dpi=150)
    plt.close(fig)

    # Calibration curve
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(bin_edges[:-1] + 0.5 / len(bin_edges), bin_accs, "s-",
            label="Accuracy per bin", color=colors[0])
    ax.plot(bin_edges[:-1] + 0.5 / len(bin_edges), bin_confs, "o-",
            label="Confidence per bin", color=colors[1])
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy / Confidence")
    ax.set_title(f"Calibration Curve (ECE={ece:.4f})")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    # Bar chart of counts
    ax2 = ax.twinx()
    ax2.bar([b + 0.5 / len(bin_edges) for b in bin_edges[:-1]],
            bin_counts, alpha=0.15, width=0.9 / len(bin_edges))
    ax2.set_ylabel("Count")
    plt.tight_layout()
    fig.savefig(output_dir / "calibration_curve.png", dpi=150)
    plt.close(fig)

    # Misclassified gallery
    mis_idx = np.where(preds != labels)[0]
    if len(mis_idx) > 0:
        n_cols = 5
        n_rows = math.ceil(min(len(mis_idx), 25) / n_cols)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))
        axes = axes.flatten()
        sample_indices = np.random.choice(mis_idx, size=min(25, len(mis_idx)), replace=False)
        for ax_i, idx in enumerate(sample_indices):
            ax_i = int(ax_i)
            ax = axes[ax_i]
            ax.text(0.5, 0.5, f"T:{names[labels[idx]]}\nP:{names[preds[idx]]}",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=7, bbox=dict(boxstyle="round", facecolor="salmon", alpha=0.8))
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        for j in range(len(sample_indices), len(axes)):
            axes[j].axis("off")
        fig.suptitle(f"Misclassified Samples ({len(mis_idx)} total, showing {min(25, len(mis_idx))})")
        plt.tight_layout()
        fig.savefig(output_dir / "misclassified_gallery.png", dpi=150)
        plt.close(fig)

    logger.info("Visualizations saved to %s", output_dir)
