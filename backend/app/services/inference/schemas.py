"""Strongly typed schemas for every inference output.

``confidence`` is stored as a fraction in [0, 1] (multiply by 100 for the
percentage form used in the API layer).
"""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field


class TopPrediction(BaseModel):
    breed: str = Field(..., description="Breed name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Probability in [0, 1]")
    rank: int = Field(..., ge=1, description="Rank, 1 = most likely")


class BreedInfo(BaseModel):
    name: str
    species: str | None = None
    origin: str | None = None
    lifespan: str | None = None
    weight: str | None = None
    temperament: str | None = None
    exercise_needs: str | None = None
    hypoallergenic: bool | None = None
    description: str | None = None
    energy_level: str | None = None
    coat_type: str | None = None


class PredictionResult(BaseModel):
    prediction: str = Field(..., description="Most likely breed")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Top-1 probability")
    top3: list[TopPrediction] = Field(default_factory=list)
    probabilities: dict[str, float] | None = Field(
        None, description="Full probability vector (only when requested)"
    )
    latency_ms: float = Field(..., ge=0.0)
    preprocess_ms: float = Field(0.0, ge=0.0)
    inference_ms: float = Field(0.0, ge=0.0)
    postprocess_ms: float = Field(0.0, ge=0.0)
    device: str = Field(..., description="Device used for inference")
    backend: str = Field(..., description="Backend used (pytorch/torchscript/onnx)")
    model: str = Field(..., description="Model architecture name")
    version: str = Field("1.0.0", description="Model version")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    request_id: str = Field(..., description="Correlation id for this request")
    image_path: str | None = Field(None, description="Source path (batch mode only)")
    image_size: tuple[int, int] | None = Field(None, description="(width, height) of input")
    unknown: bool = Field(False, description="Top confidence below unknown threshold")
    low_confidence: bool = Field(False, description="Top confidence below warning threshold")
    breed_info: BreedInfo | None = Field(None, description="Optional breed metadata")


class BatchResult(BaseModel):
    results: list[PredictionResult] = Field(default_factory=list)
    errors: list[dict] = Field(
        default_factory=list, description="[{path, error}] for failed images"
    )
    n_images: int = Field(..., ge=0, description="Requested image count")
    n_ok: int = Field(..., ge=0, description="Successful predictions")
    n_failed: int = Field(..., ge=0, description="Failed predictions")
    total_latency_ms: float = Field(..., ge=0.0)
    mean_latency_ms: float = Field(..., ge=0.0)
    device: str = ""
    backend: str = ""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    request_id: str = Field("", description="Correlation id for the whole batch")
