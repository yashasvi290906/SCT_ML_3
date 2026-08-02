"""Versioned metadata endpoints: /version, /model-info, /breeds, /breeds/{breed}, /config."""

from urllib.parse import unquote

from fastapi import APIRouter, HTTPException, Request

from app.core.config import settings
from app.core.dependencies import get_knowledge, get_prediction_api
from app.schemas.breed import BreedDetail
from app.schemas.v1.health import ConfigResponse, ModelConfigV1
from app.schemas.v1.metadata import (
    BreedDetailV1,
    BreedListV1Response,
    ModelInfoV1Response,
    ModelState,
    VersionV1Response,
)
from app.services.model_metadata import load_model_info

router = APIRouter(tags=["Metadata (v1)"])


@router.get(
    "/version",
    response_model=VersionV1Response,
    summary="Version info",
    description="Application and API version details.",
)
def version() -> VersionV1Response:
    return VersionV1Response(
        name=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=settings.DESCRIPTION,
        environment=settings.ENVIRONMENT,
        api_version=settings.API_V1_PREFIX,
    )


@router.get(
    "/model-info",
    response_model=ModelInfoV1Response,
    summary="Model metadata + live state",
    description="Static training metadata combined with the live model state.",
)
def model_info(request: Request) -> ModelInfoV1Response:
    return _model_info(request)


@router.get(
    "/model",
    response_model=ModelInfoV1Response,
    summary="Model metadata + live state",
    description="Alias of /model-info: static training metadata combined with the "
    "live model state (name, version, checkpoint epoch, accuracies, classes).",
)
def model(request: Request) -> ModelInfoV1Response:
    return _model_info(request)


def _model_info(request: Request) -> ModelInfoV1Response:
    legacy = load_model_info()
    service = get_prediction_api(request)
    loaded = service.loaded
    state = ModelState(
        loaded=loaded,
        name=service.model_name if loaded else "N/A",
        version=service.model_version,
        backend=service.backend if loaded else "N/A",
        device=service.device if loaded else "N/A",
        num_breeds=len(service.class_names) if loaded else 0,
        checkpoint=settings.MODEL_PATH,
    )
    return ModelInfoV1Response(
        **legacy.model_dump(),
        backend=state.backend,
        device=state.device,
        loaded=loaded,
        state=state,
    )


@router.get(
    "/breeds",
    response_model=BreedListV1Response,
    summary="List all breeds",
    description="Paginated-friendly list of all known breeds.",
)
def list_breeds(request: Request) -> BreedListV1Response:
    svc = get_knowledge(request)
    return BreedListV1Response(count=svc.breed_count, breeds=svc.list_breeds())


@router.get(
    "/breeds/{name}",
    response_model=BreedDetailV1,
    summary="Get breed details",
    description="Structured knowledge for a single breed.",
    responses={404: {"description": "Breed not found"}},
)
def get_breed(name: str, request: Request) -> BreedDetail:
    svc = get_knowledge(request)
    detail = svc.get_breed(unquote(name))
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Breed '{name}' not found")
    return detail


@router.get(
    "/config",
    response_model=ConfigResponse,
    summary="Runtime configuration",
    description="Publicly safe configuration of the running service.",
)
def config(request: Request) -> ConfigResponse:
    service = get_prediction_api(request)
    loaded = service.loaded
    model = None
    if loaded:
        model = ModelConfigV1(
            name=service.model_name,
            version=service.model_version,
            backend=service.backend,
            device=service.device,
            num_breeds=len(service.class_names),
            loaded=True,
        )
    return ConfigResponse(
        app_name=settings.APP_NAME,
        app_version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        api_v1_prefix=settings.API_V1_PREFIX,
        max_upload_size_mb=settings.MAX_UPLOAD_SIZE_MB,
        max_batch_files=settings.MAX_BATCH_FILES,
        max_batch_size_mb=settings.MAX_BATCH_SIZE_MB,
        confidence_threshold=settings.CONFIDENCE_THRESHOLD,
        default_top_k=settings.DEFAULT_TOP_K,
        rate_limit_enabled=settings.RATE_LIMIT_ENABLED,
        rate_limit_per_minute=settings.RATE_LIMIT_REQUESTS_PER_MINUTE,
        model=model,
    )
