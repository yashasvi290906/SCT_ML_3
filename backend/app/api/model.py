import logging

from fastapi import APIRouter

from app.schemas.model import ModelInfoResponse
from app.services.model_metadata import load_model_info

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Model"])


@router.get(
    "/model-info",
    response_model=ModelInfoResponse,
    summary="Get model metadata (cached, no disk read)",
    responses={200: {"description": "Model metadata"}},
)
def model_info() -> ModelInfoResponse:
    return load_model_info()
