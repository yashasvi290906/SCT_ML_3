"""Model metadata loading — single source of truth for /model-info.

Extracted from the legacy ``app.api.model`` router so both the legacy
and the versioned endpoints serve identical data without duplicating
the disk-reading logic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.schemas.model import ModelInfoResponse
from ml.training.config import training_config

MODELS_DIR = Path(training_config.model_dir)
METADATA_PATH = MODELS_DIR / "training_metadata.json"

_cached_info: ModelInfoResponse | None = None
_cached_mtime: float = 0.0


def load_model_info() -> ModelInfoResponse:
    """Load model info from disk — cached to avoid repeated reads."""
    global _cached_info, _cached_mtime

    if METADATA_PATH.is_file():
        current_mtime = METADATA_PATH.stat().st_mtime
    else:
        current_mtime = 0.0

    if _cached_info is not None and _cached_mtime == current_mtime:
        return _cached_info

    if not METADATA_PATH.is_file():
        _cached_info = ModelInfoResponse(
            version=training_config.version,
            dataset="N/A — no model trained yet",
            supported_breeds=[],
            num_breeds=0,
            kernel=training_config.kernel,
            feature_extraction="HOG (Histogram of Oriented Gradients)",
        )
        _cached_mtime = 0.0
        return _cached_info

    with open(METADATA_PATH) as f:
        meta: dict[str, Any] = json.load(f)

    cfg = meta.get("config", {})
    metrics = meta.get("metrics", {})
    classes = meta.get("classes", [])
    feat_meta = meta.get("feature_metadata", {})
    hog_cfg = feat_meta.get("hog_config", {})

    model_size = None
    model_path = MODELS_DIR / "model.pkl"
    if model_path.is_file():
        model_size = model_path.stat().st_size

    feature_method = "HOG"
    if hog_cfg:
        backend = hog_cfg.get("backend", "")
        orient = hog_cfg.get("orientations", "")
        ppc = hog_cfg.get("pixels_per_cell", "")
        feature_method = f"HOG (orientations={orient}, pixels_per_cell={ppc}, backend={backend})"

    _cached_info = ModelInfoResponse(
        version=meta.get("version", cfg.get("version", training_config.version)),
        training_date=meta.get("training_date"),
        dataset=feat_meta.get("source", "Oxford-IIIT Pet Dataset"),
        supported_breeds=sorted(classes),
        num_breeds=meta.get("n_classes", len(classes)),
        training_accuracy=metrics.get("test_accuracy"),
        validation_accuracy=metrics.get("val_accuracy"),
        kernel=cfg.get("kernel", training_config.kernel),
        feature_extraction=feature_method,
        model_size_bytes=model_size,
    )
    _cached_mtime = current_mtime
    return _cached_info
