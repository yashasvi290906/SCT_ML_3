"""Postprocessing: softmax, top-k extraction and schema assembly.

Kept free of I/O and model access so it is trivially testable and reusable
by every backend.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from app.services.inference.exceptions import PredictionError
from app.services.inference.schemas import TopPrediction

logger = logging.getLogger(__name__)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    logits = np.asarray(logits, dtype=np.float64)
    squeeze = logits.ndim == 1
    if squeeze:
        logits = logits[None, :]
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=-1, keepdims=True)
    return probs[0] if squeeze else probs


def top_k_predictions(
    probs: np.ndarray,
    class_names: list[str],
    k: int,
) -> list[TopPrediction]:
    """Return the top-k (breed, confidence, rank) entries."""
    if probs.ndim != 1:
        raise PredictionError(f"Expected 1-D probabilities, got {probs.ndim}D")
    if len(class_names) != probs.shape[0]:
        raise PredictionError(
            f"Probability vector ({probs.shape[0]}) does not match "
            f"class count ({len(class_names)})"
        )
    k = max(1, min(int(k), len(class_names)))
    order = np.argsort(probs)[::-1][:k]
    return [
        TopPrediction(
            breed=class_names[int(i)],
            confidence=float(probs[int(i)]),
            rank=rank + 1,
        )
        for rank, i in enumerate(order)
    ]


def probability_map(probs: np.ndarray, class_names: list[str]) -> dict[str, float]:
    """Full class → probability mapping (rounded for compactness)."""
    return {
        name: round(float(p), 6)
        for name, p in zip(class_names, probs.tolist())
    }
