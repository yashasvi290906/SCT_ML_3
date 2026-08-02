import logging

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status

from app.core.config import settings
from app.core.dependencies import predict_rate_limit
from app.core.logging import log_prediction, log_security_event
from app.core.security import validate_image_bytes, validate_upload_size
from app.schemas.prediction import PredictionData, PredictResponse, TopPrediction
from app.services.analytics import analytics
from app.services.breed_knowledge import BreedKnowledgeService
from app.services.prediction import PredictionService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Prediction"])

_fallback_service = None
_knowledge: BreedKnowledgeService | None = None


def _get_knowledge() -> BreedKnowledgeService:
    global _knowledge
    if _knowledge is None:
        _knowledge = BreedKnowledgeService()
    return _knowledge


def _decode_image(contents: bytes) -> np.ndarray | None:
    arr = np.frombuffer(contents, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _get_service():
    """Return the pre-loaded PredictionService from main.lifespan.

    Falls back to a lazily created, process-wide singleton if lifespan
    hasn't run yet (tests) — never constructs a fresh service per request,
    otherwise the model would be reloaded on every call.
    """
    from app.main import prediction_service
    if prediction_service is not None:
        return prediction_service
    from app.services.prediction import PredictionService
    global _fallback_service
    if _fallback_service is None:
        _fallback_service = PredictionService()
    return _fallback_service


@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Identify breed from uploaded image",
    responses={
        200: {"description": "Successful prediction"},
        400: {"description": "Invalid file (size, format, or corrupt)"},
        413: {"description": "File too large"},
        503: {"description": "Model not loaded"},
    },
)
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Pet image (JPG or PNG, max 10 MB)"),
) -> PredictResponse:
    predict_rate_limit(request)
    contents = await file.read()

    ok, err = validate_upload_size(contents)
    if not ok:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=err)

    ok, err = validate_image_bytes(contents, file.filename)
    if not ok:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=err)

    image = _decode_image(contents)
    if image is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to decode image. File may be corrupt or not a valid image.",
        )

    service = _get_service()
    if not service._loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Train a model first.",
        )

    val_err = service.validate_image(image)
    if val_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=val_err)

    result = service.predict_top3(image)
    top_conf = round(result.confidence * 100, 1)

    threshold = settings.CONFIDENCE_THRESHOLD * 100
    recognized = top_conf >= threshold

    top_breeds = [p["breed"] for p in result.top_predictions]
    analytics.record_prediction(
        breed=result.breed if recognized else "unknown",
        confidence=result.confidence,
        recognized=recognized,
        inference_time_ms=result.inference_time_ms,
        top_breeds=top_breeds,
    )

    if recognized:
        knowledge = _get_knowledge()
        breed_info = knowledge.get_breed(result.breed)
        log_prediction(result.breed, result.confidence, True, result.inference_time_ms)
        return PredictResponse(
            success=True,
            recognized=True,
            message=f"Identified as {result.breed} with {top_conf}% confidence.",
            prediction=PredictionData(
                breed=result.breed,
                confidence=top_conf,
                top_predictions=[
                    TopPrediction(breed=p["breed"], confidence=round(p["confidence"] * 100, 1))
                    for p in result.top_predictions
                ],
                processing_time_ms=result.inference_time_ms,
            ),
            breed_information=breed_info,
            can_contribute=False,
        )

    log_prediction(result.breed if result.breed else "unknown", result.confidence, False, result.inference_time_ms)
    return PredictResponse(
        success=True,
        recognized=False,
        message="We couldn't confidently identify this pet. The breeds below are rough guesses — your contribution can help us improve.",
        prediction=PredictionData(
            top_predictions=[
                TopPrediction(breed=p["breed"], confidence=round(p["confidence"] * 100, 1))
                for p in result.top_predictions
            ],
            processing_time_ms=result.inference_time_ms,
        ),
        can_contribute=True,
    )
