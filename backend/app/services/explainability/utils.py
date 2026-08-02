"""Shared utilities for the explainability package.

Everything here is deliberately self-contained and side-effect free so the
CAM strategies, the visualisation layer and the engine never duplicate
logic between each other.
"""

from __future__ import annotations

import base64
import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torchvision import transforms

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ExplainabilityError(RuntimeError):
    """Raised for any internal explainability failure."""


class InvalidImageError(ValueError):
    """Raised when an input image is missing, corrupt or out of range."""


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COLORMAPS: dict[str, int] = {
    "jet": cv2.COLORMAP_JET,
    "inferno": cv2.COLORMAP_INFERNO,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "magma": cv2.COLORMAP_MAGMA,
}

DEFAULT_OPACITY: float = 0.6
DEFAULT_COLORMAP: str = "jet"
ALLOWED_OPACITIES: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)
MIN_IMAGE_SIZE: int = 32
MAX_IMAGE_SIZE: int = 4096
MAX_IMAGE_CHANNELS: int = 4


def validate_colormap(colormap: str) -> str:
    key = colormap.lower()
    if key not in COLORMAPS:
        raise ValueError(
            f"Unknown colormap '{colormap}'. Choose from: {', '.join(sorted(COLORMAPS))}"
        )
    return key


def validate_opacity(opacity: float) -> float:
    return float(np.clip(opacity, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Preprocessing (identical to the inference pipeline)
# ---------------------------------------------------------------------------


def build_transform() -> transforms.Compose:
    """Return the exact preprocessing used at inference time.

    Kept in one place so explainability and inference can never drift.
    """
    from ml.pytorch.config import config as ml_config

    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(
            ml_config.image_size[0] + 32,
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.CenterCrop(ml_config.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=ml_config.mean, std=ml_config.std),
    ])


# ---------------------------------------------------------------------------
# Image loading / validation
# ---------------------------------------------------------------------------


def validate_image_array(image: np.ndarray) -> None:
    """Validate an image array, raising InvalidImageError on any problem."""
    if image is None:
        raise InvalidImageError("Image is None")
    if not isinstance(image, np.ndarray):
        raise InvalidImageError(f"Image must be a numpy array, got {type(image).__name__}")
    if image.ndim < 2:
        raise InvalidImageError(f"Image has {image.ndim} dimensions, expected at least 2")
    h, w = image.shape[:2]
    if h < MIN_IMAGE_SIZE or w < MIN_IMAGE_SIZE:
        raise InvalidImageError(f"Image too small ({w}x{h}), minimum {MIN_IMAGE_SIZE}x{MIN_IMAGE_SIZE}")
    if h > MAX_IMAGE_SIZE or w > MAX_IMAGE_SIZE:
        raise InvalidImageError(f"Image too large ({w}x{h}), maximum {MAX_IMAGE_SIZE}x{MAX_IMAGE_SIZE}")
    channels = image.shape[2] if image.ndim == 3 else 1
    if channels not in (1, 3, 4):
        raise InvalidImageError(f"Unsupported channels: {channels}, expected 1, 3 or 4")


def load_image(path: str | Path) -> np.ndarray:
    """Load an image from disk as an RGB uint8 array.

    Raises InvalidImageError for missing or corrupt files.
    """
    image_path = Path(path)
    if not image_path.is_file():
        raise InvalidImageError(f"Image file not found: {image_path}")
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise InvalidImageError(f"Failed to decode image (corrupt file): {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    validate_image_array(rgb)
    return rgb


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode raw image bytes (e.g. an API upload) into an RGB array."""
    if not data:
        raise InvalidImageError("Empty image payload")
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise InvalidImageError("Failed to decode image. File may be corrupt or not an image.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    validate_image_array(rgb)
    return rgb


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------


def max_normalize(values: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Safely scale an array to [0, 1] by its maximum.

    Guarantees a finite, NaN-free output even for constant or empty inputs.
    """
    values = np.asarray(values, dtype=np.float32)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    maximum = float(values.max()) if values.size else 0.0
    if maximum <= eps:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip(values / maximum, 0.0, 1.0).astype(np.float32)


def heatmap_to_uint8(heatmap: np.ndarray) -> np.ndarray:
    """Convert a float [0, 1] heatmap to an 8-bit single channel image."""
    return np.clip(np.nan_to_num(heatmap, nan=0.0) * 255.0, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Activation region analysis
# ---------------------------------------------------------------------------


def largest_activated_region(
    heatmap: np.ndarray,
    threshold: float = 0.6,
) -> dict[str, Any]:
    """Locate the most activated connected region of a heatmap.

    Returns bbox ``(x, y, w, h)`` in image coordinates, the region centre as
    normalized fractions ``(cx, cy)``, the coverage percentage and the area of
    the largest region relative to the total activated area.

    Falls back to the whole image when nothing is above ``threshold``.
    """
    h, w = heatmap.shape[:2]
    binary = heatmap_to_uint8(heatmap) >= int(round(max(0.0, min(1.0, threshold)) * 255))
    binary_u8 = binary.astype(np.uint8)
    if not binary_u8.any():
        coverage = 0.0
        return {
            "threshold": threshold,
            "coverage": coverage,
            "bbox": (0, 0, w, h),
            "center": (0.5, 0.5),
            "peak_activation": float(np.max(heatmap)) if heatmap.size else 0.0,
            "activated_pixels": 0,
            "total_pixels": h * w,
        }

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_u8, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(np.argmax(areas)) + 1

    x, y, bw, bh, _ = stats[largest]
    cx = (x + bw / 2.0) / w
    cy = (y + bh / 2.0) / h
    activated_pixels = int(np.count_nonzero(binary))
    return {
        "threshold": threshold,
        "coverage": activated_pixels / (h * w),
        "bbox": (int(x), int(y), int(bw), int(bh)),
        "center": (float(cx), float(cy)),
        "peak_activation": float(np.max(heatmap)),
        "activated_pixels": activated_pixels,
        "total_pixels": h * w,
    }


# ---------------------------------------------------------------------------
# Encoding / misc
# ---------------------------------------------------------------------------


def image_to_base64(image_rgb: np.ndarray) -> str:
    """Encode an RGB image as a base64 PNG string."""
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ExplainabilityError("Failed to encode PNG image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def peak_memory_mb(device: torch.device | None = None) -> float | None:
    """Return peak memory usage in MB.

    CUDA: peak GPU memory allocated by PyTorch.
    CPU: current process RSS sampled via psutil (0 overhead vs. tracemalloc).
    """
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    try:
        import psutil

        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:  # noqa: BLE001 - memory reporting must never fail requests
        return None


def timed_ms(start: float) -> float:
    """Elapsed milliseconds since a perf_counter start."""
    return (time.perf_counter() - start) * 1000.0
