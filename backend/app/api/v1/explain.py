"""Versioned explainability endpoints: /predict/explain and /explain."""

from fastapi import APIRouter, File, Query, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.dependencies import (
    get_current_request_id,
    get_explain_api,
    upload_rate_limit,
)
from app.core.exceptions import FileTooLargeError, ImageValidationError
from app.core.security import validate_image_bytes, validate_upload_size
from app.schemas.v1.explain import ExplainV1Response
from app.services.explainability.utils import DEFAULT_COLORMAP

router = APIRouter(tags=["Explainability (v1)"])


@router.post(
    "/explain",
    operation_id="predict_explain_alias",
    response_model=ExplainV1Response,
    summary="Predict breed and explain the model's focus",
    description="Alias of /predict/explain: Grad-CAM / Grad-CAM++ / HiResCAM "
    "heatmaps, overlays, activation statistics and a structured explanation, "
    "returned as base64 PNGs.",
    responses={
        200: {"description": "Successful prediction with explanation"},
        400: {"description": "Invalid file or parameters"},
        413: {"description": "File too large"},
        429: {"description": "Rate limit exceeded"},
        503: {"description": "Model not loaded"},
    },
)
@router.post(
    "/predict/explain",
    response_model=ExplainV1Response,
    summary="Predict breed and explain the model's focus",
    description="Grad-CAM / Grad-CAM++ / HiResCAM heatmaps, overlays, activation "
    "statistics and a structured explanation, returned as base64 PNGs.",
    responses={
        200: {"description": "Successful prediction with explanation"},
        400: {"description": "Invalid file or parameters"},
        413: {"description": "File too large"},
        429: {"description": "Rate limit exceeded"},
        503: {"description": "Model not loaded"},
    },
)
async def predict_explain(
    request: Request,
    file: UploadFile = File(..., description="Pet image (JPG/PNG/WebP, max 10 MB)"),
    method: str = Query(
        "gradcam",
        pattern="^(gradcam|gradcam\\+\\+|hirescam)$",
        description="CAM algorithm",
    ),
    opacity: float = Query(0.6, ge=0.2, le=1.0, description="Overlay opacity"),
    colormap: str = Query(
        DEFAULT_COLORMAP,
        pattern="^(jet|inferno|viridis|magma)$",
        description="Heatmap colormap",
    ),
    target_class: int | None = Query(
        None, ge=0, le=36, description="Explain a specific class (default: predicted)"
    ),
) -> ExplainV1Response:
    upload_rate_limit(request)
    contents = await file.read()

    ok, err = validate_upload_size(contents)
    if not ok:
        raise FileTooLargeError(detail=err)
    ok, err = validate_image_bytes(contents, file.filename)
    if not ok:
        raise ImageValidationError(detail=err)

    service = get_explain_api(request)
    return await run_in_threadpool(
        service.explain,
        contents,
        method=method,
        opacity=opacity,
        colormap=colormap,
        target_class=target_class,
        request_id=get_current_request_id(request),
    )
