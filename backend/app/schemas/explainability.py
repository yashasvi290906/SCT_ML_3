"""Pydantic schemas for the explainability endpoints."""

from pydantic import BaseModel, Field

from app.schemas.breed import BreedDetail
from app.schemas.prediction import TopPrediction


class ExplainResponse(BaseModel):
    success: bool = Field(..., description="Whether the explanation was generated")
    prediction: str = Field(..., description="Predicted breed")
    confidence: float = Field(..., ge=0.0, le=100.0, description="Confidence percentage (0–100)")
    top3: list[TopPrediction] = Field(..., description="Top-3 predictions")
    method: str = Field(..., description="CAM algorithm used")
    target_layer: str = Field(..., description="Network layer that was explained")
    original: str = Field(..., description="Original image, base64-encoded PNG")
    heatmap: str = Field(..., description="Colored heatmap, base64-encoded PNG")
    overlay: str = Field(..., description="Heatmap overlay, base64-encoded PNG")
    card: str = Field(..., description="Prediction card, base64-encoded PNG")
    activation_stats: dict = Field(..., description="Activation statistics (coverage, bbox, center)")
    explanation: dict = Field(..., description="Structured textual explanation")
    timings: dict[str, float] = Field(..., description="inference / heatmap / overlay ms")
    peak_memory_mb: float | None = Field(None, description="Peak memory during explanation")
    breed_information: BreedDetail | None = Field(None, description="Structured breed knowledge")
    error: str | None = Field(None, description="Error message (null on success)")
