"""Versioned health / readiness / configuration schemas."""

from pydantic import BaseModel, Field


class CheckResult(BaseModel):
    check: str = Field(..., description="Check name (model, database, ...)")
    status: str = Field(..., description="pass / warn / fail")
    detail: str = Field("", description="Human-readable detail")


class LiveResponse(BaseModel):
    status: str = Field("alive", description="Liveness status")
    timestamp: str = Field(..., description="ISO 8601 timestamp (UTC)")


class ReadyResponse(BaseModel):
    status: str = Field(..., description="ready / not_ready")
    model_loaded: bool = Field(..., description="Whether the ML model is loaded")
    database_connected: bool = Field(..., description="Whether MongoDB is connected")
    device: str | None = Field(None, description="Inference device (e.g. cpu, cuda)")
    uptime_seconds: float | None = Field(None, description="Seconds since process start")
    checks: list[CheckResult] = Field(default_factory=list, description="Individual readiness checks")


class ConfigResponse(BaseModel):
    app_name: str = Field(..., description="Application name")
    app_version: str = Field(..., description="Application version")
    environment: str = Field(..., description="Runtime environment")
    api_v1_prefix: str = Field(..., description="Versioned API prefix")
    max_upload_size_mb: int = Field(..., description="Maximum single-file upload size")
    max_batch_files: int = Field(..., description="Maximum files per batch request")
    max_batch_size_mb: int = Field(..., description="Maximum total batch payload size")
    confidence_threshold: float = Field(..., description="Recognition confidence threshold (0–1)")
    default_top_k: int = Field(..., description="Default number of ranked predictions")
    rate_limit_enabled: bool = Field(..., description="Whether rate limiting is active")
    rate_limit_per_minute: int = Field(..., description="Prediction rate limit per IP")
    model: "ModelConfigV1 | None" = Field(None, description="Loaded model summary")


class ModelConfigV1(BaseModel):
    name: str = Field(..., description="Model architecture name")
    version: str = Field(..., description="Model version")
    backend: str = Field(..., description="Inference backend")
    device: str = Field(..., description="Inference device")
    num_breeds: int = Field(..., description="Number of supported breeds")
    loaded: bool = Field(..., description="Whether the model is loaded")
