"""Small, dependency-light utilities shared across the inference package."""

from __future__ import annotations

import logging
import time
import tracemalloc
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Identifiers / time
# ---------------------------------------------------------------------------


def new_request_id(prefix: str = "inf") -> str:
    """Short unique correlation id, e.g. ``inf-a1b2c3d4e5f6``."""
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def elapsed_ms(start: float) -> float:
    """Milliseconds since a ``time.perf_counter`` start."""
    return (time.perf_counter() - start) * 1000.0


# ---------------------------------------------------------------------------
# Memory reporting
# ---------------------------------------------------------------------------


def memory_stats(device_type: str | None = None) -> dict[str, float | None]:
    """Best-effort memory snapshot: RSS, tracemalloc peak, CUDA allocated."""
    stats: dict[str, float | None] = {"rss_mb": None, "trace_peak_mb": None, "cuda_mb": None}
    try:
        import psutil

        stats["rss_mb"] = float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:  # pragma: no cover - psutil may be unavailable
        pass
    if tracemalloc.is_tracing():
        stats["trace_peak_mb"] = float(tracemalloc.get_traced_memory()[1]) / (1024.0 * 1024.0)
    if device_type == "cuda":
        import torch

        if torch.cuda.is_available():
            stats["cuda_mb"] = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    return stats


def format_bytes(size_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(size_bytes) < 1024.0 or unit == "GB":
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} GB"


# ---------------------------------------------------------------------------
# Image format detection (magic bytes, extension-independent)
# ---------------------------------------------------------------------------

_EXT_TO_FORMAT = {
    ".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP",
    ".bmp": "BMP", ".tif": "TIFF", ".tiff": "TIFF",
}
SUPPORTED_FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "TIFF")
SUPPORTED_EXTENSIONS = tuple(_EXT_TO_FORMAT)


def detect_format(data: bytes) -> str | None:
    """Identify image format from magic bytes; None if unrecognized."""
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "WEBP"
    if data.startswith(b"BM"):
        return "BMP"
    if data.startswith(b"II*\x00") or data.startswith(b"MM\x00*"):
        return "TIFF"
    return None


def format_from_path(path: str | Path) -> str | None:
    return _EXT_TO_FORMAT.get(Path(path).suffix.lower())


def format_from_filename(filename: str | None) -> str | None:
    if not filename:
        return None
    return _EXT_TO_FORMAT.get(Path(filename).suffix.lower())


def sanitize_stem(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name) or "image"
