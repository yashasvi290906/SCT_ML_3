"""Versioned API schemas (production envelope)."""

from app.schemas.v1.batch import (
    BatchItem,
    BatchV1Response,
    BatchFile,
)
from app.schemas.v1.errors import ErrorDetail, ErrorResponse
from app.schemas.v1.explain import ExplainV1Response
from app.schemas.v1.health import (
    ConfigResponse,
    LiveResponse,
    ReadyResponse,
)
from app.schemas.v1.metadata import (
    BreedListV1Response,
    ModelInfoV1Response,
    ModelState,
)
from app.schemas.v1.predict import PredictV1Response, TopPredictionV1

__all__ = [
    "BatchFile",
    "BatchItem",
    "BatchV1Response",
    "BreedListV1Response",
    "ConfigResponse",
    "ErrorDetail",
    "ErrorResponse",
    "ExplainV1Response",
    "LiveResponse",
    "ModelInfoV1Response",
    "ModelState",
    "PredictV1Response",
    "ReadyResponse",
    "TopPredictionV1",
]
