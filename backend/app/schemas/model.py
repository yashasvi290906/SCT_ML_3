from pydantic import BaseModel, Field


class ModelInfoResponse(BaseModel):
    version: str = Field(..., description="Current model version tag")
    training_date: str | None = Field(None, description="ISO 8601 timestamp of the last training run")
    dataset: str = Field(..., description="Dataset name used for training")
    supported_breeds: list[str] = Field(..., description="List of all breed names the model can classify")
    num_breeds: int = Field(..., description="Total number of supported breeds")
    training_accuracy: float | None = Field(None, ge=0.0, le=1.0, description="Top-1 accuracy on held-out test set")
    validation_accuracy: float | None = Field(None, ge=0.0, le=1.0, description="Top-1 accuracy on validation set")
    kernel: str = Field(..., description="SVM kernel type")
    feature_extraction: str = Field(..., description="Feature extraction method")
    model_size_bytes: int | None = Field(None, ge=0, description="Size of the serialised model file in bytes")
