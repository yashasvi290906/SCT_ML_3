"""Versioned prediction endpoints: /predict, /predict/top3, /predict/url,
/predict/base64, /predict/batch (alias: /predict-batch).

Routes validate input and delegate to :class:`PredictionApiService` —
no inference logic here.  Heavy synchronous inference runs in a worker
thread (``run_in_threadpool``) so the event loop never blocks.
"""

from __future__ import annotations

import csv
import io
import logging
import zipfile
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from fastapi import APIRouter, File, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.core.dependencies import (
    get_current_request_id,
    get_knowledge,
    get_prediction_api,
    predict_rate_limit,
    upload_rate_limit,
)
from app.core.exceptions import BadRequestError, BatchTooLargeError, FileTooLargeError
from app.schemas.v1.batch import BatchFile as BatchFileSchema
from app.schemas.v1.predict import PredictV1Response, TopPredictionV1
from app.services.api.prediction import BatchOutcome
from app.services.breed_knowledge import BreedKnowledgeService
from app.services.inference.schemas import PredictionResult

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Prediction (v1)"])


class UrlPredictRequest(BaseModel):
    url: str = Field(..., description="Remote image URL (http/https)")
    top_k: int = Field(settings.DEFAULT_TOP_K, ge=1, le=10, description="Number of ranked predictions")


class Base64PredictRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded image (optionally data-URI prefixed)")
    top_k: int = Field(settings.DEFAULT_TOP_K, ge=1, le=10, description="Number of ranked predictions")


def _breed_info(request: Request, breed: str) -> object | None:
    """Full breed knowledge for a recognized prediction (best effort)."""
    try:
        svc: BreedKnowledgeService = get_knowledge(request)
        return svc.get_breed(breed)
    except Exception:  # noqa: BLE001 - knowledge lookup must never fail prediction
        logger.debug("Breed knowledge lookup failed", exc_info=True)
        return None


def _to_v1_response(request: Request, result: PredictionResult) -> PredictV1Response:
    """Map an engine PredictionResult to the versioned response schema."""
    recognized = result.confidence >= settings.CONFIDENCE_THRESHOLD
    return PredictV1Response(
        success=True,
        prediction=result.prediction,
        confidence=round(result.confidence * 100, 2),
        top3=[
            TopPredictionV1(breed=t.breed, confidence=round(t.confidence * 100, 2), rank=t.rank)
            for t in result.top3
        ],
        latency_ms=result.latency_ms,
        timestamp=result.timestamp,
        model=result.model,
        model_version=result.version,
        backend=result.backend,
        device=result.device,
        request_id=result.request_id,
        recognized=recognized,
        message=(
            f"Identified as {result.prediction} with {result.confidence * 100:.1f}% confidence."
            if recognized
            else "We couldn't confidently identify this pet."
        ),
        breed_information=_breed_info(request, result.prediction) if recognized else None,
        image_size=tuple(result.image_size) if result.image_size else None,
    )


@router.post(
    "/predict",
    response_model=PredictV1Response,
    summary="Identify breed from an uploaded image",
    description="Multipart upload (JPG/PNG/WebP, max 10 MB). Returns the top prediction, "
    "top-3 rankings, latency, and model metadata.",
    responses={
        200: {"description": "Successful prediction"},
        400: {"description": "Invalid file (size, format, or corrupt)"},
        413: {"description": "File too large"},
        429: {"description": "Rate limit exceeded"},
        503: {"description": "Model not loaded"},
    },
)
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Pet image (JPG/PNG/WebP)"),
    top_k: int = Query(settings.DEFAULT_TOP_K, ge=1, le=10, description="Number of ranked predictions"),
):
    predict_rate_limit(request)
    service = get_prediction_api(request)
    contents = await file.read()
    result = await run_in_threadpool(
        service.predict_bytes,
        contents,
        filename=file.filename,
        top_k=top_k,
        source="api",
        request_id=get_current_request_id(request),
    )
    return _to_v1_response(request, result)


@router.post(
    "/predict/top3",
    response_model=PredictV1Response,
    summary="Identify breed with top-3 rankings",
    description="Same as /predict but always returns exactly three ranked predictions.",
    responses={
        200: {"description": "Successful prediction"},
        400: {"description": "Invalid file (size, format, or corrupt)"},
        413: {"description": "File too large"},
        429: {"description": "Rate limit exceeded"},
        503: {"description": "Model not loaded"},
    },
)
async def predict_top3(
    request: Request,
    file: UploadFile = File(..., description="Pet image (JPG/PNG/WebP)"),
):
    predict_rate_limit(request)
    service = get_prediction_api(request)
    contents = await file.read()
    result = await run_in_threadpool(
        service.predict_bytes,
        contents,
        filename=file.filename,
        top_k=3,
        source="api",
        request_id=get_current_request_id(request),
    )
    return _to_v1_response(request, result)


@router.post(
    "/predict/url",
    response_model=PredictV1Response,
    summary="Identify breed from a remote image URL",
    description="Fetches the image server-side (10s timeout, max 10 MB) and predicts.",
    responses={
        200: {"description": "Successful prediction"},
        400: {"description": "Invalid URL or non-image content"},
        413: {"description": "Remote image too large"},
        429: {"description": "Rate limit exceeded"},
        502: {"description": "Remote fetch failed"},
        503: {"description": "Model not loaded"},
    },
)
async def predict_url(
    request: Request,
    body: UrlPredictRequest,
):
    predict_rate_limit(request)
    service = get_prediction_api(request)
    result = await run_in_threadpool(
        service.predict_url,
        body.url,
        top_k=body.top_k,
        source="url",
        request_id=get_current_request_id(request),
    )
    return _to_v1_response(request, result)


@router.post(
    "/predict/base64",
    response_model=PredictV1Response,
    summary="Identify breed from a base64-encoded image",
    description="Accepts a base64 (optionally data-URI prefixed) JPG/PNG string.",
    responses={
        200: {"description": "Successful prediction"},
        400: {"description": "Invalid base64 payload or non-image content"},
        413: {"description": "File too large"},
        429: {"description": "Rate limit exceeded"},
        503: {"description": "Model not loaded"},
    },
)
async def predict_base64(
    request: Request,
    body: Base64PredictRequest,
):
    predict_rate_limit(request)
    service = get_prediction_api(request)
    result = await run_in_threadpool(
        service.predict_base64,
        body.image,
        filename=None,
        top_k=body.top_k,
        source="base64",
        request_id=get_current_request_id(request),
    )
    return _to_v1_response(request, result)


@router.post(
    "/predict-batch",
    operation_id="predict_batch_alias",
    summary="Batch prediction (files or ZIP)",
    description="Alias of /predict/batch: predict up to "
    f"{settings.MAX_BATCH_FILES} images in one request. "
    "Upload multiple files or a single ZIP archive. "
    "Output format: json (default), csv, or zip (annotated images).",
    responses={
        200: {"description": "Batch processed"},
        400: {"description": "Invalid files"},
        413: {"description": "Batch too large"},
        429: {"description": "Rate limit exceeded"},
        503: {"description": "Model not loaded"},
    },
)
@router.post(
    "/predict/batch",
    summary="Batch prediction (files or ZIP)",
    description=f"Predict up to {settings.MAX_BATCH_FILES} images in one request. "
    "Upload multiple files or a single ZIP archive. "
    "Output format: json (default), csv, or zip (annotated images).",
    responses={
        200: {"description": "Batch processed"},
        400: {"description": "Invalid files"},
        413: {"description": "Batch too large"},
        429: {"description": "Rate limit exceeded"},
        503: {"description": "Model not loaded"},
    },
)
async def predict_batch(
    request: Request,
    format: str = Query("json", pattern="^(json|csv|zip)$", description="Output format"),
    top_k: int = Query(settings.DEFAULT_TOP_K, ge=1, le=10, description="Number of ranked predictions"),
    files: list[UploadFile] = File(default=[], description="Multiple images"),
    zip: UploadFile | None = File(None, description="Optional ZIP archive of images"),
):
    upload_rate_limit(request)
    service = get_prediction_api(request)
    top_k = max(1, min(10, top_k))

    if zip is not None and files:
        raise BadRequestError(message="Provide either 'files' or 'zip', not both")

    request_id = get_current_request_id(request) or f"batch-{uuid4().hex[:12]}"

    max_batch_bytes = settings.MAX_BATCH_SIZE_MB * 1024 * 1024
    max_file_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    if zip is not None:
        if zip.size is not None and zip.size > max_batch_bytes:
            raise BatchTooLargeError(
                message=f"Batch exceeds the maximum total size of {settings.MAX_BATCH_SIZE_MB} MB"
            )
        contents = await zip.read()
        outcome = await run_in_threadpool(
            service.predict_batch_zip,
            contents,
            filename=zip.filename or "batch.zip",
            top_k=top_k,
            request_id=request_id,
        )
    else:
        if not files:
            raise BadRequestError(message="No files provided")
        batch_files = []
        for i, f in enumerate(files):
            if f.size is not None and f.size > max_file_bytes:
                raise FileTooLargeError(
                    message=(
                        f"File '{f.filename}' too large. Maximum allowed: "
                        f"{settings.MAX_UPLOAD_SIZE_MB} MB"
                    )
                )
            batch_files.append(
                BatchFileSchema(filename=f.filename or f"file_{i}", contents=await f.read())
            )
        outcome = await run_in_threadpool(
            service.predict_batch,
            batch_files,
            top_k=top_k,
            request_id=request_id,
        )

    if format == "json":
        return outcome.to_schema()
    if format == "csv":
        return _csv_response(outcome)
    return _annotated_zip_response(outcome)


def _csv_response(outcome: BatchOutcome) -> StreamingResponse:
    """Flattened CSV of per-file results."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["filename", "prediction", "confidence_pct", "recognized", "latency_ms", "error"])
    for item in outcome.items:
        writer.writerow([
            item.filename,
            item.prediction or "",
            item.confidence if item.confidence is not None else "",
            "true" if item.recognized else "false",
            item.latency_ms if item.latency_ms is not None else "",
            item.error or "",
        ])
    csv_bytes = buffer.getvalue().encode("utf-8")
    return StreamingResponse(
        iter([csv_bytes]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="batch_{outcome.batch_id}.csv"'},
    )


def _annotated_zip_response(outcome: BatchOutcome) -> StreamingResponse:
    """ZIP of original images annotated with prediction + confidence."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for item in outcome.items:
            if item.error is not None or item.prediction is None:
                continue
            raw = outcome.sources.get(item.filename)
            if raw is None:
                continue
            image = _decode_cv2(raw)
            if image is None:
                continue
            label = f"{item.prediction} ({item.confidence:.1f}%)"
            ok, encoded = cv2.imencode(".jpg", _annotate(image, label))
            if ok:
                stem = Path(item.filename).stem or "image"
                archive.writestr(f"{stem}_annotated.jpg", encoded.tobytes())
    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="batch_{outcome.batch_id}_annotated.zip"'},
    )


def _decode_cv2(data: bytes) -> np.ndarray | None:
    """Decode bytes to a BGR array (None when corrupt)."""
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _annotate(image: np.ndarray, label: str) -> np.ndarray:
    """Draw a prediction label bar onto the bottom of the image."""
    canvas = image.copy()
    height = canvas.shape[0]
    width = canvas.shape[1]
    cv2.rectangle(canvas, (0, height - 48), (max(0, width - 1), height), (0, 0, 0), -1)
    cv2.putText(
        canvas, label, (12, height - 16), cv2.FONT_HERSHEY_SIMPLEX,
        0.9, (255, 255, 255), 2, cv2.LINE_AA,
    )
    return canvas
