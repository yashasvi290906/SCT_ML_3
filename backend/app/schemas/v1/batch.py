"""Versioned batch prediction schemas."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class BatchFile(BaseModel):
    filename: str = Field(..., description="Original filename")
    contents: bytes = Field(..., description="Raw file bytes")


class BatchItem(BaseModel):
    filename: str = Field(..., description="Original filename")
    prediction: str | None = Field(None, description="Predicted breed (null on error)")
    confidence: float | None = Field(None, ge=0.0, le=100.0, description="Top-1 confidence percentage (0–100)")
    latency_ms: float | None = Field(None, ge=0.0, description="Prediction latency in milliseconds")
    recognized: bool = Field(False, description="Whether the prediction is confident")
    error: str | None = Field(None, description="Per-file error message (null on success)")


class BatchV1Response(BaseModel):
    success: bool = Field(..., description="Whether the batch was processed")
    batch_id: str = Field(..., description="Correlation id for the whole batch")
    total: int = Field(..., ge=0, description="Number of files received")
    succeeded: int = Field(..., ge=0, description="Number of successful predictions")
    failed: int = Field(..., ge=0, description="Number of failed files")
    results: list[BatchItem] = Field(..., description="Per-file results")
    mean_latency_ms: float = Field(0.0, ge=0.0, description="Mean prediction latency in milliseconds")
    model: str = Field(..., description="Model architecture name")
    model_version: str = Field(..., description="Model version")
    timestamp: datetime = Field(..., description="Batch timestamp (UTC)")


BatchFormat = Literal["json", "csv", "zip"]
