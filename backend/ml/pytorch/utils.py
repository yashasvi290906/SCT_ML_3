"""Shared helpers for the explainability module.

Contains the exception hierarchy, timing utilities and all signal
extraction / geometry analysis helpers (activation regions, bounding
boxes, blur, lighting, background distraction). Every signal is derived
exclusively from the input image and the activation map - nothing is
guessed.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger("ml.pytorch.explainability")

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ExplainabilityError(RuntimeError):
    """Base class for all explainability failures."""


class UnsupportedArchitectureError(ExplainabilityError):
    """Raised when the model has no detectable convolutional target layer."""


class HookRegistrationError(ExplainabilityError):
    """Raised when forward/backward hooks cannot be registered."""


class GradientComputationError(ExplainabilityError):
    """Raised when the backward pass fails during CAM computation."""


class VisualizationError(ExplainabilityError):
    """Raised when heatmap / overlay rendering or export fails."""


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

@dataclass
class Timer:
    """Wall-clock stopwatch returning milliseconds."""

    started: float | None = None

    def start(self) -> Timer:
        self.started = time.perf_counter()
        return self

    def elapsed_ms(self) -> float:
        if self.started is None:
            return 0.0
        return (time.perf_counter() - self.started) * 1000.0


@contextmanager
def timed_section(timings: dict[str, float], name: str) -> Iterator[None]:
    """Record the wall-clock time of a section into ``timings[name]`` (ms)."""
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = round((time.perf_counter() - started) * 1000.0, 2)


# ---------------------------------------------------------------------------
# Activation map math
# ---------------------------------------------------------------------------

def normalize_map(map_: np.ndarray) -> np.ndarray:
    """Normalize a 2D map to float32 in [0, 1].

    All-zero (or constant) maps return a zero map instead of dividing by
    zero, so downstream code never sees NaN or infinities.
    """
    array = np.asarray(map_, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D map, got {array.ndim}D")
    vmin = float(array.min())
    vmax = float(array.max())
    if vmax <= vmin:
        return np.zeros_like(array)
    return (array - vmin) / (vmax - vmin)


def coverage_fraction(heatmap: np.ndarray, threshold: float = 0.5) -> float:
    """Fraction of pixels whose normalized activation exceeds ``threshold``."""
    norm = normalize_map(heatmap)
    return float(np.mean(norm >= threshold)) if norm.size else 0.0


GRID_CELLS: dict[tuple[int, int], str] = {
    (0, 0): "top-left", (0, 1): "top-center", (0, 2): "top-right",
    (1, 0): "middle-left", (1, 1): "center", (1, 2): "middle-right",
    (2, 0): "bottom-left", (2, 1): "bottom-center", (2, 2): "bottom-right",
}


def cell_grid(heatmap: np.ndarray) -> np.ndarray:
    """Mean activation of each cell of a 3x3 grid over the map."""
    height, width = heatmap.shape[:2]
    grid = np.zeros((3, 3), dtype=np.float32)
    for row in range(3):
        for col in range(3):
            cell = heatmap[
                row * height // 3:(row + 1) * height // 3,
                col * width // 3:(col + 1) * width // 3,
            ]
            grid[row, col] = float(cell.mean()) if cell.size else 0.0
    return grid


def cell_label_at(heatmap: np.ndarray, cx: float, cy: float) -> str:
    """3x3 grid cell name for a normalized (cx, cy) point."""
    row = min(2, max(0, int(cy * 3)))
    col = min(2, max(0, int(cx * 3)))
    return GRID_CELLS[(row, col)]


def most_influential_cell(heatmap: np.ndarray) -> str:
    """Name of the 3x3 grid cell with the highest mean activation."""
    row, col = np.unravel_index(int(np.argmax(cell_grid(heatmap))), (3, 3))
    return GRID_CELLS[(row, col)]


def iou(box_a: dict[str, float], box_b: dict[str, float]) -> float:
    """Intersection-over-union of two normalized boxes."""
    ax1, ay1 = box_a["x"], box_a["y"]
    ax2, ay2 = ax1 + box_a["width"], ay1 + box_a["height"]
    bx1, by1 = box_b["x"], box_b["y"]
    bx2, by2 = bx1 + box_b["width"], by1 + box_b["height"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Connected-component analysis (cv2 based, no extra dependencies)
# ---------------------------------------------------------------------------

def connected_regions(
    mask: np.ndarray,
    values: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """List connected components of a boolean mask.

    Each entry: ``{x, y, width, height, area, intensity_sum}`` in pixels.
    ``intensity_sum`` is the sum of ``values`` inside the component (or
    the component area when ``values`` is None).
    """
    binary = np.asarray(mask, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    regions: list[dict[str, Any]] = []
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if area <= 0:
            continue
        if values is not None:
            mask_i = labels == label
            intensity_sum = float(np.asarray(values, dtype=np.float64)[mask_i].sum())
        else:
            intensity_sum = float(area)
        regions.append({
            "x": int(x),
            "y": int(y),
            "width": int(width),
            "height": int(height),
            "area": int(area),
            "intensity_sum": intensity_sum,
        })
    regions.sort(key=lambda r: r["intensity_sum"], reverse=True)
    return regions


def detect_focus_regions(
    heatmap: np.ndarray,
    top_k: int = 3,
    min_importance: float = 0.2,
    threshold: float = 0.5,
) -> list[dict[str, float]]:
    """Detect the strongest activation regions.

    The map is normalized to [0, 1], thresholded, and split into
    connected components. Every component whose mean activation
    (relative to the global peak) clears ``min_importance`` is returned,
    sorted by importance, capped at ``top_k``.

    Returns normalized boxes: ``{x, y, width, height, importance}``.
    """
    norm = normalize_map(heatmap)
    height, width = norm.shape
    if height == 0 or width == 0:
        return []
    mask = (norm >= threshold).astype(np.uint8)
    regions = connected_regions(mask, values=norm)
    results: list[dict[str, float]] = []
    for region in regions:
        mean_value = region["intensity_sum"] / max(1, region["area"])
        importance = float(mean_value)  # peak of normalized map is 1.0
        if importance < min_importance:
            continue
        results.append({
            "x": round(region["x"] / width, 4),
            "y": round(region["y"] / height, 4),
            "width": round(region["width"] / width, 4),
            "height": round(region["height"] / height, 4),
            "importance": round(importance, 4),
        })
        if len(results) >= top_k:
            break
    return results


def estimate_bbox(heatmap: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Estimate the object region from activation thresholding.

    The largest connected component above ``threshold`` defines the box.
    If nothing clears the threshold, lower thresholds are tried
    (0.35 -> 0.2 -> 0.1 -> 0.0) so a degenerate map still yields a
    deterministic box instead of crashing.

    Returns normalized ``{x, y, width, height}``.
    """
    norm = normalize_map(heatmap)
    height, width = norm.shape
    if height == 0 or width == 0:
        return {"x": 0.0, "y": 0.0, "width": 0.0, "height": 0.0}
    fallbacks = [threshold, 0.35, 0.2, 0.1, 0.0]
    for level in fallbacks:
        mask = (norm >= level).astype(np.uint8)
        regions = connected_regions(mask)
        if regions:
            region = regions[0]
            return {
                "x": round(region["x"] / width, 4),
                "y": round(region["y"] / height, 4),
                "width": round(region["width"] / width, 4),
                "height": round(region["height"] / height, 4),
            }
    return {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0}


def detect_multiple_subjects(
    focus_regions: list[dict[str, float]],
    min_importance: float = 0.3,
    max_iou: float = 0.25,
) -> bool:
    """True when two strong, spatially separated regions are present.

    This is a conservative proxy for "multiple animals in frame": two or
    more activation clusters that are individually important and barely
    overlap.
    """
    strong = [r for r in focus_regions if r["importance"] >= min_importance]
    for i in range(len(strong)):
        for j in range(i + 1, len(strong)):
            if iou(strong[i], strong[j]) <= max_iou:
                return True
    return False


# ---------------------------------------------------------------------------
# Image-quality signals (used for low-confidence reasoning)
# ---------------------------------------------------------------------------

def blur_score(image: Image.Image) -> float:
    """Variance of the Laplacian over the grayscale image (lower = blurrier)."""
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def mean_brightness(image: Image.Image) -> float:
    """Mean pixel value in [0, 255]."""
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    return float(gray.mean())


def edge_activation_ratio(heatmap: np.ndarray, margin: float = 0.1) -> float:
    """Fraction of total activation falling in the outer ``margin`` band.

    High values mean the model is looking at the frame edges - a
    measurable sign of background distraction.
    """
    norm = normalize_map(heatmap)
    height, width = norm.shape
    if height == 0 or width == 0:
        return 0.0
    margin_h = max(1, int(height * margin))
    margin_w = max(1, int(width * margin))
    inner = norm[margin_h:height - margin_h, margin_w:width - margin_w]
    total = float(norm.sum())
    if total <= 0.0:
        return 0.0
    return float((total - inner.sum()) / total)


# ---------------------------------------------------------------------------
# Geometry labels
# ---------------------------------------------------------------------------

def describe_bbox(bbox: dict[str, float]) -> str:
    """Human description of a normalized bounding box (size + position)."""
    area = bbox["width"] * bbox["height"]
    if area >= 0.85:
        return "spanning nearly the full image"
    if area <= 0.12:
        return "small and localized"
    return "moderately sized"
