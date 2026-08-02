from pydantic import BaseModel, Field

from app.schemas.breed import BreedDetail


class TopPrediction(BaseModel):
    breed: str = Field(..., description="Predicted breed name")
    confidence: float = Field(..., ge=0.0, le=100.0, description="Confidence percentage (0–100)")


class PredictionData(BaseModel):
    breed: str | None = Field(None, description="Most likely breed (null if unrecognized)")
    confidence: float | None = Field(None, ge=0.0, le=100.0, description="Confidence for top prediction")
    top_predictions: list[TopPrediction] = Field(..., description="Ranked predictions")
    processing_time_ms: float = Field(..., ge=0, description="Inference time in milliseconds")


class PredictResponse(BaseModel):
    success: bool = Field(..., description="Whether the request was processed")
    recognized: bool = Field(..., description="Whether a breed was confidently identified")
    message: str = Field(..., description="Human-readable result message")
    prediction: PredictionData | None = Field(None, description="Prediction result (null on error)")
    breed_information: BreedDetail | None = Field(None, description="Structured breed knowledge (null if unrecognized or unknown)")
    can_contribute: bool = Field(False, description="Whether the user can submit this image to improve the model")
    error: str | None = Field(None, description="Error message (null on success)")
