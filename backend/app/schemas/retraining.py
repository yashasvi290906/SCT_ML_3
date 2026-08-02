from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, ConfigDict


class RetrainingRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    mode: str = Field(
        "dry_run",
        pattern=r"^(dry_run|full)$",
        description="dry_run = preview report only; full = generate features + train + save",
    )
    notes: str = Field("", max_length=1000, description="Optional notes for this retraining run")


class RetrainingReport(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    dataset: dict[str, Any] = Field(default_factory=dict, description="Dataset stats (samples, features, breeds)")
    previous_model: dict[str, Any] | None = Field(None, description="Previous active model metrics")
    new_model: dict[str, Any] | None = Field(None, description="Newly trained model metrics (null in dry_run)")
    comparison: dict[str, Any] | None = Field(None, description="Delta: new vs previous")
    training_time_seconds: float = Field(0.0)
    model_version: str = Field("", description="Assigned version tag (empty for dry_run)")
    model_id: str = Field("", description="MongoDB _id of saved model (empty for dry_run)")


class RetrainingResponse(BaseModel):
    success: bool = Field(..., description="Whether the operation succeeded")
    message: str = Field(..., description="Human-readable result")
    report: RetrainingReport | None = Field(None, description="Detailed retraining report")


class ModelVersionSummary(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: str = Field(..., alias="_id")
    version: str = ""
    description: str = ""
    kernel: str = ""
    accuracy: float | None = None
    val_accuracy: float | None = None
    dataset_version: str = ""
    model_size_bytes: int | None = None
    classes: list[str] = Field(default_factory=list)
    is_active: bool = False
    created_at: str | None = None


class ModelVersionListResponse(BaseModel):
    count: int = 0
    items: list[ModelVersionSummary] = Field(default_factory=list)


class DeployRequest(BaseModel):
    reviewer: str = Field(..., min_length=1, max_length=100, description="Admin confirming deployment")


class DeployResponse(BaseModel):
    success: bool = Field(...)
    message: str = Field(...)
    version: str = Field("", description="Newly deployed model version")
