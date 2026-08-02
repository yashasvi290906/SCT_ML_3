"""Structured, automatically-derived explanations of model focus.

Everything here is computed from the activation map alone:

* activation coverage (fraction of pixels above threshold),
* the most influential region (3×3 image grid, argmax of cell means),
* all grid regions that light up,
* a bounding rectangle + centre point,
* hedged spatial hints — anatomical wording ("head area") is only emitted
  when the activated region satisfies a strict position heuristic (upper
  portion of the image, plausible size), and is always phrased as an
  inference, never as a fact.  No features are invented.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.services.explainability.utils import largest_activated_region

GRID_ROWS = ("top", "middle", "bottom")
GRID_COLS = ("left", "center", "right")

# 3×3 grid cell label matrix
_CELL_NAMES = {
    (0, 0): "top-left", (0, 1): "top-center", (0, 2): "top-right",
    (1, 0): "middle-left", (1, 1): "center", (1, 2): "middle-right",
    (2, 0): "bottom-left", (2, 1): "bottom-center", (2, 2): "bottom-right",
}


@dataclass
class ActivationStats:
    """Statistics about where the model looked (image coordinates)."""

    threshold: float
    coverage: float
    bbox: tuple[int, int, int, int]       # (x, y, w, h) in pixels
    center: tuple[float, float]           # normalized (cx, cy) in [0, 1]
    peak_activation: float
    activated_pixels: int
    total_pixels: int
    image_height: int
    image_width: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "coverage": round(self.coverage, 4),
            "bbox": {
                "x": int(self.bbox[0]), "y": int(self.bbox[1]),
                "width": int(self.bbox[2]), "height": int(self.bbox[3]),
            },
            "center": {
                "x": round(self.center[0], 4),
                "y": round(self.center[1], 4),
            },
            "peak_activation": round(self.peak_activation, 4),
            "activated_pixels": int(self.activated_pixels),
            "total_pixels": int(self.total_pixels),
            "image_height": int(self.image_height),
            "image_width": int(self.image_width),
        }


def compute_activation_stats(
    heatmap: np.ndarray,
    threshold: float = 0.6,
) -> ActivationStats:
    """Derive ActivationStats from a float [0, 1] heatmap."""
    region = largest_activated_region(heatmap, threshold)
    return ActivationStats(
        threshold=region["threshold"],
        coverage=float(region["coverage"]),
        bbox=region["bbox"],
        center=region["center"],
        peak_activation=float(region["peak_activation"]),
        activated_pixels=region["activated_pixels"],
        total_pixels=region["total_pixels"],
        image_height=int(heatmap.shape[0]),
        image_width=int(heatmap.shape[1]),
    )


def _cell_grid(heatmap: np.ndarray) -> np.ndarray:
    h, w = heatmap.shape[:2]
    grid = np.zeros((3, 3), dtype=np.float32)
    for row in range(3):
        for col in range(3):
            y0, y1 = row * h // 3, (row + 1) * h // 3
            x0, x1 = col * w // 3, (col + 1) * w // 3
            cell = heatmap[y0:y1, x0:x1]
            grid[row, col] = float(cell.mean()) if cell.size else 0.0
    return grid


def most_influential_region(heatmap: np.ndarray) -> str:
    """Name of the grid cell with the highest mean activation."""
    grid = _cell_grid(heatmap)
    row, col = np.unravel_index(int(np.argmax(grid)), grid.shape)
    return _CELL_NAMES[(row, col)]


def active_regions(heatmap: np.ndarray, threshold: float = 0.6) -> list[str]:
    """Names of grid cells whose mean activation exceeds ``threshold``."""
    grid = _cell_grid(heatmap)
    return [
        _CELL_NAMES[(row, col)]
        for row in range(3)
        for col in range(3)
        if grid[row, col] >= threshold
    ]


def _spatial_hints(stats: ActivationStats) -> list[str]:
    """Hedged spatial descriptors derived purely from region geometry."""
    hints: list[str] = []
    cy = stats.center[1]
    bbox_h_frac = stats.bbox[3] / max(1, stats.image_height)
    bbox_w_frac = stats.bbox[2] / max(1, stats.image_width)

    if cy < 0.45 and bbox_h_frac < 0.65 and bbox_w_frac < 0.95:
        hints.append(
            "the upper portion of the image — likely the head area in "
            "typical centered pet photos"
        )
    elif cy >= 0.55:
        hints.append("the lower portion of the image — likely the body/foreground area")

    if stats.coverage < 0.15:
        hints.append("attention is highly localized")
    elif stats.coverage > 0.7:
        hints.append("attention is spread broadly across the image")

    if bbox_w_frac > 0.9 and bbox_h_frac > 0.9:
        hints.append("the activated region spans nearly the full image")
    return hints


def build_explanation(
    heatmap: np.ndarray,
    stats: ActivationStats,
    prediction: str,
    confidence: float,
    method: str,
    threshold: float = 0.6,
) -> dict[str, Any]:
    """Assemble the structured explanation for one class."""
    region = most_influential_region(heatmap)
    regions = active_regions(heatmap, threshold)
    hints = _spatial_hints(stats)

    summary = (
        f"The {method} explanation concentrates on the {region} of the image, "
        f"covering {stats.coverage * 100:.0f}% of pixels with peak activation "
        f"{stats.peak_activation:.2f}."
    )
    return {
        "prediction": prediction,
        "confidence": round(float(confidence), 4),
        "summary": summary,
        "focus_regions": regions or [region],
        "most_influential_region": region,
        "activation_coverage": round(float(stats.coverage), 4),
        "most_influential_region_area_fraction": round(
            float(stats.bbox[2] * stats.bbox[3]) / max(1, stats.total_pixels), 4
        ),
        "bounding_rectangle": {
            "x": int(stats.bbox[0]), "y": int(stats.bbox[1]),
            "width": int(stats.bbox[2]), "height": int(stats.bbox[3]),
        },
        "center_point": {
            "x": round(float(stats.center[0]), 4),
            "y": round(float(stats.center[1]), 4),
        },
        "anatomical_hints": hints,
    }
