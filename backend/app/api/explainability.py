"""Explainability API — POST /predict/explain.

Returns prediction, confidence, top-3, heatmap/overlay/card as base64 PNGs,
activation statistics and a structured explanation.

The engine holds its own model instance, so explainability can never
interfere with the live prediction service.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile, status

from app.core.config import settings
from app.core.dependencies import upload_rate_limit
from app.core.logging import log_prediction
from app.core.security import validate_image_bytes, validate_upload_size
from app.schemas.explainability import ExplainResponse
from app.schemas.prediction import TopPrediction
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

router = APIRouter(tags=["Explainability"])

_knowledge: BreedKnowledgeService | None = None
_engine_cache: ExplainabilityEngine | None = None
_engine_lock = threading.Lock()


def _get_knowledge() -> BreedKnowledgeService:
    global _knowledge
    if _knowledge is None:
        _knowledge = BreedKnowledgeService()
    return _knowledge


def _get_engine(method: str) -> ExplainabilityEngine:
    """Return a cached engine (lazy init; one model instance reused).

    Locked so concurrent requests can never close an engine that another
    request is still using.
    """
    global _engine_cache
    with _engine_lock:
        if _engine_cache is None or _engine_cache.method != method:
            if _engine_cache is not None:
                _engine_cache.close()
            _engine_cache = ExplainabilityEngine(method=method)
        return _engine_cache


@router.post(
    "/predict/explain",
    response_model=ExplainResponse,
    summary="Predict breed and explain the model's focus",
    responses={
        200: {"description": "Successful prediction with explanation"},
        400: {"description": "Invalid file or parameters"},
        413: {"description": "File too large"},
        503: {"description": "Model not loaded"},
    },
)
async def predict_explain(
    request: Request,
    file: UploadFile = File(..., description="Pet image (JPG or PNG, max 10 MB)"),
    method: str = Query("gradcam", pattern="^(gradcam|gradcam\\+\\+|hirescam)$",
                        description="CAM algorithm"),
    opacity: float = Query(0.6, ge=0.2, le=1.0, description="Overlay opacity"),
    colormap: str = Query(DEFAULT_COLORMAP, pattern="^(jet|inferno|viridis|magma)$",
                          description="Heatmap colormap"),
    target_class: int | None = Query(None, ge=0, le=36,
                                     description="Explain a specific class (default: predicted)"),
) -> ExplainResponse:
    upload_rate_limit(request)
    contents = await file.read()

    ok, err = validate_upload_size(contents)
    if not ok:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=err)

    ok, err = validate_image_bytes(contents, file.filename)
    if not ok:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=err)

    try:
        image = decode_image_bytes(contents)
    except InvalidImageError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    engine = _get_engine(method)
    try:
        explanation = engine.explain_image(
            image,
            target_classes=[target_class] if target_class is not None else None,
        )
    except (InvalidImageError, ExplainabilityError) as exc:
        logger.error("Explainability failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    primary = explanation.primary_class()
    stats: dict[str, Any] = explanation.activation_stats.get(primary, {})
    text: dict[str, Any] = explanation.explanations.get(primary, {})

    breed_info = None
    recognized = explanation.confidence >= settings.CONFIDENCE_THRESHOLD
    if recognized:
        breed_info = _get_knowledge().get_breed(explanation.prediction)
    log_prediction(explanation.prediction, explanation.confidence, recognized,
                   explanation.timings.get("inference_ms", 0.0), explainable=True)

    return ExplainResponse(
        success=True,
        prediction=explanation.prediction,
        confidence=round(explanation.confidence * 100, 2),
        top3=[
            TopPrediction(breed=t["breed"], confidence=round(t["confidence"] * 100, 2))
            for t in explanation.top3
        ],
        method=explanation.method,
        target_layer=explanation.target_layer,
        original=image_to_base64(image),
        heatmap=image_to_base64(_heatmap_rgb(explanation.heatmaps[primary], image)),
        overlay=image_to_base64(explanation.overlays[primary]),
        card=image_to_base64(_card(explanation, primary, image)),
        activation_stats=stats,
        explanation=text,
        timings=explanation.timings,
        peak_memory_mb=explanation.peak_memory_mb,
        breed_information=breed_info,
    )


def _heatmap_rgb(heatmap: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Colored heatmap resized to the original image resolution."""
    heat = cv2.resize(heatmap, (image.shape[1], image.shape[0]),
                      interpolation=cv2.INTER_LINEAR)
    return colorize_heatmap(max_normalize(heat))


def _card(explanation, primary: int, image: np.ndarray) -> np.ndarray:
    """Prediction card at original image resolution."""
    heat = cv2.resize(explanation.heatmaps[primary],
                      (image.shape[1], image.shape[0]),
                      interpolation=cv2.INTER_LINEAR)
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
    )
