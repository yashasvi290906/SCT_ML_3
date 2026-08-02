"""PredictionService — FastAPI-facing wrapper around the inference engine.

Thin compatibility layer kept for the API / lifespan / health endpoints.
All model loading, preprocessing, calibration and postprocessing logic
lives in :mod:`app.services.inference`; this class only maps between the
legacy API surface (BGR numpy input, percentage-free fractions, metadata
dict) and the new typed engine.  No inference logic lives here.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.services.inference import (
    InferenceConfig,
    InferencePredictor,
    InvalidImage,
    ModelLoader,
)
from app.core.logging import log_model_event

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    breed: str = ""
    confidence: float = 0.0
    top_predictions: list[dict[str, Any]] = field(default_factory=list)
    inference_time_ms: float = 0.0
    model_name: str = ""
    model_version: str = ""


class PredictionService:
    """Compatibility facade over :class:`InferencePredictor`.

    Accepts the same inputs as before (BGR numpy arrays from the API
    upload path) and returns the same :class:`PredictionResult` dataclass,
    so callers and tests never change.
    """

    def __init__(self, checkpoint_path: str | Path = "ml/pytorch/checkpoints/best_model.pth"):
        self.checkpoint_path = Path(checkpoint_path)
        self.metadata: dict = {}
        self.class_names: list[str] = []

        config = InferenceConfig(checkpoint_path=self.checkpoint_path)
        self._loader = ModelLoader(config)
        self._predictor = InferencePredictor(loader=self._loader)

        self._load_artifacts()
        self._loaded = self._loader.loaded
        if self._loaded:
            logger.info("PredictionService ready: %s classes, checkpoint=%s",
                        len(self.class_names), self.checkpoint_path)
            log_model_event("loaded", self.model_version, n_classes=len(self.class_names))

    def _load_artifacts(self) -> None:
        """Load metadata lazily and attempt eager model load (logs on failure)."""
        try:
            self._loader.load()
        except Exception as exc:  # noqa: BLE001 - keep service alive without a model
            logger.warning("Model not loaded at startup: %s", exc)
            return

        self.class_names = list(self._loader.class_names)

        from ml.pytorch.config import config as ml_config

        meta_path = ml_config.output_dir / "training_metadata.json"
        if meta_path.is_file():
            try:
                with open(meta_path) as f:
                    self.metadata = json.load(f)
            except (OSError, json.JSONDecodeError):
                logger.warning("Could not read training metadata: %s", meta_path)
        self.metadata.setdefault("version", self._loader.version)

    @property
    def model_version(self) -> str:
        return str(self.metadata.get("version", self._loader.version))

    @property
    def model_name(self) -> str:
        return self._loader.model_name

    @property
    def predictor(self) -> InferencePredictor:
        """The underlying engine predictor (shared with the v1 service)."""
        return self._predictor

    def validate_image(self, image: Any) -> str | None:
        """Return an error message if ``image`` is invalid, else None.

        Mirrors the legacy message format while reusing the engine's rules.
        """
        if image is None:
            return "Image is None"
        if not isinstance(image, np.ndarray):
            return "Image must be a numpy array"
        try:
            # Engine validation (min/max size, channels); never processed here.
            self._predictor.preprocessing.from_numpy(image, color_order="bgr")
            return None
        except InvalidImage as exc:
            return str(exc)

    def _predict_proba(
        self,
        image: Any,
        top_k: int = 3,
    ) -> tuple[str, float, list[tuple[str, float]], float]:
        """Return (top_breed, top_conf, top_k_list, latency_ms)."""
        if not self._loaded:
            return ("unknown", 0.0, [], 0.0)
        result = self._predictor.predict(image, color_order="bgr", top_k=top_k)
        top_k_list = [(t.breed, t.confidence) for t in result.top3]
        return result.prediction, result.confidence, top_k_list, result.latency_ms

    def predict(self, image: Any) -> PredictionResult:
        top_breed, top_conf, _, latency = self._predict_proba(image, top_k=1)
        return PredictionResult(
            breed=top_breed,
            confidence=round(top_conf, 4),
            top_predictions=[{"breed": top_breed, "confidence": round(top_conf, 4)}],
            inference_time_ms=round(latency, 2),
            model_name=self.model_name if self._loaded else "N/A",
            model_version=self.model_version,
        )

    def predict_top3(self, image: Any) -> PredictionResult:
        top_breed, top_conf, top_k, latency = self._predict_proba(image, top_k=3)
        return PredictionResult(
            breed=top_breed,
            confidence=round(top_conf, 4),
            top_predictions=[
                {"breed": b, "confidence": round(c, 4)}
                for b, c in top_k[:3]
            ],
            inference_time_ms=round(latency, 2),
            model_name=self.model_name if self._loaded else "N/A",
            model_version=self.model_version,
        )

    def close(self) -> None:
        self._loader.close()
        self._loaded = False
