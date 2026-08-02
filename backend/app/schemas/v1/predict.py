"""Versioned prediction schemas."""

from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.breed import BreedDetail


class TopPredictionV1(BaseModel):
    breed: str = Field(..., description="Breed name")
    confidence: float = Field(..., ge=0.0, le=100.0, description="Confidence percentage (0–100)")
    rank: int = Field(..., ge=1, description="Rank, 1 = most likely")


class PredictV1Response(BaseModel):
    success: bool = Field(..., description="Whether the request was processed")
    prediction: str = Field(..., description="Most likely breed")
    confidence: float = Field(..., ge=0.0, le=100.0, description="Top-1 confidence percentage (0–100)")
    top3: list[TopPredictionV1] = Field(..., description="Top-3 ranked predictions")
    latency_ms: float = Field(..., ge=0.0, description="Total prediction latency in milliseconds")
    timestamp: datetime = Field(..., description="Prediction timestamp (UTC)")
    model: str = Field(..., description="Model architecture name")
    model_version: str = Field(..., description="Model version")
    backend: str = Field(..., description="Inference backend (pytorch/torchscript/onnx)")
    device: str = Field(..., description="Device used for inference")
    request_id: str = Field(..., description="Correlation id for this request")
    recognized: bool = Field(..., description="Whether the top prediction is confident enough")
    message: str = Field(..., description="Human-readable result message")
    breed_information: BreedDetail | None = Field(None, description="Structured breed knowledge (when recognized)")
    image_size: tuple[int, int] | None = Field(None, description="(width, height) of the input image")
