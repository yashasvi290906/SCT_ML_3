"""Versioned metadata schemas (model info, breeds, version)."""

from pydantic import BaseModel, Field

from app.schemas.breed import BreedDetail, BreedSummary


class ModelState(BaseModel):
    loaded: bool = Field(..., description="Whether the model is loaded")
    name: str = Field(..., description="Model architecture name")
    version: str = Field(..., description="Model version")
    backend: str = Field(..., description="Inference backend")
    device: str = Field(..., description="Inference device")
    num_breeds: int = Field(..., description="Number of supported breeds")
    checkpoint: str = Field(..., description="Checkpoint path")


class ModelInfoV1Response(BaseModel):
    model_config = {"protected_namespaces": ()}

    version: str = Field(..., description="Current model version tag")
    dataset: str = Field(..., description="Dataset name used for training")
    supported_breeds: list[str] = Field(..., description="All breed names the model can classify")
    num_breeds: int = Field(..., description="Total number of supported breeds")
    training_accuracy: float | None = Field(None, ge=0.0, le=1.0, description="Top-1 accuracy on held-out test set")
    validation_accuracy: float | None = Field(None, ge=0.0, le=1.0, description="Top-1 accuracy on validation set")
    feature_extraction: str = Field(..., description="Feature extraction method")
    model_size_bytes: int | None = Field(None, ge=0, description="Size of the serialised model file in bytes")
    backend: str | None = Field(None, description="Inference backend")
    device: str | None = Field(None, description="Inference device")
    loaded: bool = Field(False, description="Whether the model is loaded")
    state: ModelState | None = Field(None, description="Live model state")


class BreedListV1Response(BaseModel):
    count: int = Field(..., description="Total number of breeds returned")
    breeds: list[BreedSummary] = Field(..., description="List of available breeds")


class BreedDetailV1(BreedDetail):
    """Breed detail (same shape as the legacy endpoint)."""


class VersionV1Response(BaseModel):
    name: str = Field(..., description="Application name")
    version: str = Field(..., description="Current API version")
    description: str = Field(..., description="Application description")
    environment: str = Field(..., description="Runtime environment")
    api_version: str = Field(..., description="Versioned API identifier")
