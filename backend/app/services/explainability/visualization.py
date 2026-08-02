"""Visualization helpers: heatmap colorization, overlays, region drawing and
the prediction card.

All functions operate on RGB uint8 images and return RGB uint8 images, so the
engine, CLI and API share one code path.  The prediction card is rendered
with matplotlib and returned as an RGB array (it is also saved to disk by the
engine when an output directory is configured).
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from app.services.explainability.utils import (
    COLORMAPS,
    ExplainabilityError,
    heatmap_to_uint8,
    validate_colormap,
    validate_opacity,
)

logger = logging.getLogger(__name__)


def colorize_heatmap(heatmap: np.ndarray, colormap: str = "jet") -> np.ndarray:
    """Map a float [0, 1] heatmap to an RGB image using an OpenCV colormap."""
    key = validate_colormap(colormap)
    if heatmap.shape[0] == 0 or heatmap.shape[1] == 0:
        raise ExplainabilityError("Cannot colorize an empty heatmap")
    gray = heatmap_to_uint8(heatmap)
    colored_bgr = cv2.applyColorMap(gray, COLORMAPS[key])
    return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)


def overlay_heatmap(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    colormap: str = "jet",
    opacity: float = 0.6,
) -> np.ndarray:
    """Blend ``heatmap`` over ``image_rgb`` (both resized to image shape)."""
    opacity = validate_opacity(opacity)
    if heatmap.shape[:2] != image_rgb.shape[:2]:
        heatmap = cv2.resize(
            heatmap,
            (image_rgb.shape[1], image_rgb.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    heat_rgb = colorize_heatmap(heatmap, colormap)
    overlay = cv2.addWeighted(image_rgb, 1.0 - opacity, heat_rgb, opacity, 0.0)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def draw_activation_region(
    image_rgb: np.ndarray,
    stats: dict[str, Any],
    color: tuple[int, int, int] = (255, 51, 51),
) -> np.ndarray:
    """Draw the bounding rectangle and center marker of the activated region."""
    canvas = image_rgb.copy()
    bbox = stats.get("bbox", stats)
    if isinstance(bbox, dict):
        x, y, w, h = bbox["x"], bbox["y"], bbox["width"], bbox["height"]
    else:
        x, y, w, h = bbox
    cv2.rectangle(canvas, (int(x), int(y)), (int(x + w), int(y + h)), color,
                  max(2, image_rgb.shape[1] // 300))
    center = stats.get("center", stats)
    if isinstance(center, dict):
        cx, cy = center["x"], center["y"]
    else:
        cx, cy = center
    cx = int(cx * image_rgb.shape[1])
    cy = int(cy * image_rgb.shape[0])
    radius = max(3, image_rgb.shape[1] // 200)
    cv2.circle(canvas, (cx, cy), radius, color, -1)
    cv2.circle(canvas, (cx, cy), radius * 2, color, 2)
    label = f"Activated {stats['coverage'] * 100:.0f}%"
    cv2.putText(
        canvas, label, (int(x), max(20, int(y) - 8)), cv2.FONT_HERSHEY_SIMPLEX,
        max(0.5, image_rgb.shape[1] / 800.0), color, 2, cv2.LINE_AA,
    )
    return canvas


def render_prediction_card(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    overlay: np.ndarray,
    prediction: str,
    confidence: float,
    top3: list[tuple[str, float]],
    stats: dict[str, Any],
    explanation: dict[str, Any],
    method: str,
    target_layer: str,
    colormap: str = "jet",
    breed_info: dict[str, Any] | None = None,
) -> np.ndarray:
    """Render a publication-style explanation card and return it as an RGB array."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    image_with_region = draw_activation_region(image_rgb, stats)

    with plt.rc_context({
        "font.family": "serif",
        "axes.grid": False,
        "figure.dpi": 100,
    }):
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        (ax_orig, ax_heat), (ax_overlay, ax_text) = axes

        ax_orig.imshow(image_with_region)
        ax_orig.set_title("Original + activated region")
        ax_orig.axis("off")

        ax_heat.imshow(heatmap, cmap=colormap, vmin=0.0, vmax=1.0)
        ax_heat.set_title(f"Heatmap ({method})")
        ax_heat.axis("off")

        ax_overlay.imshow(overlay)
        ax_overlay.set_title("Overlay")
        ax_overlay.axis("off")

        ax_text.axis("off")
        info: list[str] = [
            f"Prediction: {prediction}",
            f"Confidence: {confidence * 100:.2f}%",
            "",
            "Top-3:",
        ]
        info += [f"  {i + 1}. {name} — {prob * 100:.2f}%" for i, (name, prob) in enumerate(top3)]
        info += [
            "",
            f"Activation coverage: {stats['coverage'] * 100:.1f}%",
            f"Most influential region: {explanation.get('most_influential_region', 'n/a')}",
        ]
        if breed_info and isinstance(breed_info, dict):
            info += [
                "",
                f"Breed info: {breed_info.get('description', '')[:160]}",
            ]
        ax_text.text(
            0.02, 0.98, "\n".join(info), va="top", ha="left",
            fontsize=11, family="serif", transform=ax_text.transAxes,
        )
        fig.suptitle(f"{prediction} — {method} explanation", fontsize=15, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.canvas.draw()
        buffer = np.asarray(fig.canvas.buffer_rgba())
        rgb = buffer[:, :, :3].copy()
        plt.close(fig)
    return rgb
