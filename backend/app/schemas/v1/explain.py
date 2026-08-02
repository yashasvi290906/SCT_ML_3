"""Versioned explainability schemas."""

from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.breed import BreedDetail
from app.schemas.v1.predict import TopPredictionV1


class ExplainV1Response(BaseModel):
    success: bool = Field(..., description="Whether the explanation was generated")
    prediction: str = Field(..., description="Predicted breed")
    confidence: float = Field(..., ge=0.0, le=100.0, description="Top-1 confidence percentage (0–100)")
    top3: list[TopPredictionV1] = Field(..., description="Top-3 ranked predictions")
    method: str = Field(..., description="CAM algorithm used (gradcam/gradcam++/hirescam)")
    target_layer: str = Field(..., description="Network layer that was explained")
    original: str = Field(..., description="Original image, base64-encoded PNG")
    heatmap: str = Field(..., description="Colored heatmap, base64-encoded PNG")
    overlay: str = Field(..., description="Heatmap overlay, base64-encoded PNG")
    card: str = Field(..., description="Prediction card, base64-encoded PNG")
    activation_stats: dict = Field(..., description="Activation statistics (coverage, bbox, center)")
    explanation: dict = Field(..., description="Structured textual explanation")
    timings: dict[str, float] = Field(..., description="inference / heatmap / overlay ms")
    peak_memory_mb: float | None = Field(None, description="Peak memory during explanation")
    request_id: str = Field(..., description="Correlation id for this request")
    model: str = Field(..., description="Model architecture name")
    model_version: str = Field(..., description="Model version")
    timestamp: datetime = Field(..., description="Explanation timestamp (UTC)")
    breed_information: BreedDetail | None = Field(None, description="Structured breed knowledge (when recognized)")
