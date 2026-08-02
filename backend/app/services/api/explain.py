"""ExplainApiService — v1 explainability facade.

Caches a single :class:`ExplainabilityEngine` per CAM method (one model
instance reused, never interfering with the prediction service) and
assembles the versioned explainability payload.

Rendering parameters (opacity / colormap) are *not* part of the cache
key: they are applied at render time by the engine, so varying them
never triggers a model reload.

All heavy lifting (Grad-CAM, HiResCAM, activation stats, overlays) stays
in :mod:`app.services.explainability`; this module only orchestrates.
"""

from __future__ import annotations

import functools
import json
import logging
import threading
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np

from app.core.config import settings
from app.core.exceptions import ImageValidationError
from app.core.logging import log_prediction
from app.schemas.v1.explain import ExplainV1Response
from app.services.api import resolve_checkpoint_path
from app.services.breed_knowledge import BreedKnowledgeService
from app.services.explainability import (
    ExplainabilityEngine,
    ExplainabilityError,
    InvalidImageError,
)
from app.services.explainability.utils import (
    DEFAULT_COLORMAP,
    decode_image_bytes,
    image_to_base64,
    max_normalize,
)
from app.services.explainability.visualization import (
    colorize_heatmap,
    render_prediction_card,
)

logger = logging.getLogger(__name__)


class ExplainApiService:
    """Versioned explainability service (cached engine per method)."""

    def __init__(self) -> None:
        self._engine: ExplainabilityEngine | None = None
        self._engine_method: str = ""
        self._engine_lock = threading.Lock()
        self._knowledge: BreedKnowledgeService | None = None

    # ── Status ──────────────────────────────────────────────────────

    @property
    def engine(self) -> ExplainabilityEngine | None:
        return self._engine

    @property
    @functools.lru_cache(maxsize=1)
    def model_version(self) -> str:
        """Model version from training metadata (cached after first read)."""
        try:
            from ml.pytorch.config import config as ml_config

            meta_path = ml_config.output_dir / "training_metadata.json"
            if meta_path.is_file():
                with open(meta_path) as f:
                    return str(json.load(f).get("version", "1.0.0"))
        except Exception:  # noqa: BLE001
            pass
        return "1.0.0"

    def _get_engine(self, method: str) -> ExplainabilityEngine:
        """Return the cached engine for *method*, building it once.

        Guarded by a lock: concurrent requests with different methods must
        never close an engine that is mid-request.
        """
        with self._engine_lock:
            if self._engine is not None and self._engine_method == method:
                return self._engine
            if self._engine is not None:
                self._engine.close()
            self._engine = ExplainabilityEngine(
                checkpoint_path=resolve_checkpoint_path(),
                method=method,
            )
            self._engine_method = method
            return self._engine

    def _get_knowledge(self) -> BreedKnowledgeService:
        if self._knowledge is None:
            self._knowledge = BreedKnowledgeService()
        return self._knowledge

    # ── Entry point ─────────────────────────────────────────────────

    def explain(
        self,
        contents: bytes,
        method: str = "gradcam",
        opacity: float = 0.6,
        colormap: str = DEFAULT_COLORMAP,
        target_class: int | None = None,
        request_id: str = "",
    ) -> ExplainV1Response:
        """Generate a full explanation payload from raw image bytes."""
        try:
            image = decode_image_bytes(contents)
        except InvalidImageError as exc:
            raise ImageValidationError(detail=str(exc)) from exc

        engine = self._get_engine(method)
        try:
            explanation = engine.explain_image(
                image,
                target_classes=[target_class] if target_class is not None else None,
                opacity=opacity,
                colormap=colormap,
            )
        except (InvalidImageError, ExplainabilityError) as exc:
            logger.error("Explainability failed: %s", exc, exc_info=True)
            raise ImageValidationError(detail=str(exc)) from exc

        primary = explanation.primary_class()
        stats: dict[str, Any] = explanation.activation_stats.get(primary, {})
        text: dict[str, Any] = explanation.explanations.get(primary, {})

        recognized = explanation.confidence >= settings.CONFIDENCE_THRESHOLD
        breed_info = None
        if recognized:
            breed_info = self._get_knowledge().get_breed(explanation.prediction)

        log_prediction(
            explanation.prediction,
            explanation.confidence,
            recognized,
            explanation.timings.get("inference_ms", 0.0),
            explainable=True,
            source="v1-explain",
        )

        return ExplainV1Response(
            success=True,
            prediction=explanation.prediction,
            confidence=round(explanation.confidence * 100, 2),
            top3=[
                {"breed": t["breed"], "confidence": round(t["confidence"] * 100, 2), "rank": rank + 1}
                for rank, t in enumerate(explanation.top3)
            ],
            method=explanation.method,
            target_layer=explanation.target_layer,
            original=image_to_base64(image),
            heatmap=image_to_base64(_heatmap_rgb(explanation.heatmaps[primary], image, colormap)),
            overlay=image_to_base64(explanation.overlays[primary]),
            card=image_to_base64(_card(explanation, primary, image, colormap)),
            activation_stats=stats,
            explanation=text,
            timings=explanation.timings,
            peak_memory_mb=explanation.peak_memory_mb,
            request_id=request_id,
            model=engine.method.upper(),
            model_version=self.model_version,
            timestamp=datetime.now(timezone.utc),
            breed_information=breed_info,
        )

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.close()
            except Exception:  # noqa: BLE001
                logger.debug("Explain engine close failed", exc_info=True)
            self._engine = None


def _heatmap_rgb(heatmap: np.ndarray, image: np.ndarray, colormap: str = "jet") -> np.ndarray:
    """Colored heatmap resized to the original image resolution."""
    heat = cv2.resize(heatmap, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    return colorize_heatmap(max_normalize(heat), colormap=colormap)


def _card(
    explanation: "PredictionExplanation",
    primary: int,
    image: np.ndarray,
    colormap: str,
) -> np.ndarray:
    """Prediction card at original image resolution."""
    heat = cv2.resize(
        explanation.heatmaps[primary],
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    return render_prediction_card(
        image_rgb=image,
        heatmap=max_normalize(heat),
        overlay=explanation.overlays[primary],
        prediction=explanation.prediction,
        confidence=explanation.confidence,
        top3=[(t["breed"], t["confidence"]) for t in explanation.top3],
        stats=explanation.activation_stats[primary],
        explanation=explanation.explanations[primary],
        method=explanation.method,
        target_layer=explanation.target_layer,
        colormap=colormap,
    )
