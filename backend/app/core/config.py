import json
from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Host-list settings are decoded manually (below) instead of by
# pydantic-settings' JSON decoder, so empty values in .env
# (e.g. `TRUSTED_HOSTS=`) fall back to the default instead of crashing
# startup with a json.loads("") error.
HOST_LIST = Annotated[list[str], NoDecode]


# Comma-separated or JSON-array allow-list of Host header values.
HOST_LIST_DEFAULTS = {
    "CORS_ORIGINS": ["http://localhost:3000"],
    "ALLOWED_ORIGINS": ["http://localhost:3000"],
    "TRUSTED_HOSTS": ["*"],
}


class Settings(BaseSettings):
    APP_NAME: str = "PetInsight AI"
    APP_VERSION: str = "1.0.0"
    DESCRIPTION: str = (
        "Backend API for PetInsight AI — pet breed identification and exploration"
    )
    ENVIRONMENT: str = "development"

    @property
    def DEBUG(self) -> bool:
        return self.ENVIRONMENT.lower() != "production"

    @property
    def LOG_LEVEL(self) -> str:
        return "DEBUG" if self.DEBUG else "INFO"

    STRUCTURED_LOG: bool = False

    CORS_ORIGINS: HOST_LIST = ["http://localhost:3000"]
    ALLOWED_ORIGINS: HOST_LIST = ["http://localhost:3000"]

    # Comma-separated or JSON-array allow-list of Host header values.
    # "*" permits any host (recommended behind a proxy that performs host
    # filtering). Example:
    # TRUSTED_HOSTS=["petinsight.example.com","api.petinsight.example.com"]
    TRUSTED_HOSTS: HOST_LIST = ["*"]

    @field_validator("CORS_ORIGINS", "ALLOWED_ORIGINS", "TRUSTED_HOSTS", mode="before")
    @classmethod
    def _coerce_host_list(cls, value, info):
        """Accept JSON arrays, comma-separated strings, or empty → default."""
        if value is None:
            return HOST_LIST_DEFAULTS[info.field_name]
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return HOST_LIST_DEFAULTS[info.field_name]
            if value.startswith("["):
                try:
                    return json.loads(value)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON list for host setting: {value!r}") from exc
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    API_V1_PREFIX: str = "/api/v1"
    DOCS_URL: str = "/docs"
    REDOC_URL: str = "/redoc"
    OPENAPI_URL: str = "/openapi.json"

    MONGODB_URI: str | None = None
    MONGODB_DB_NAME: str = "petinsight_ai"

    CONFIDENCE_THRESHOLD: float = 0.60
    DUPLICATE_THRESHOLD: float = 0.55

    CLOUDINARY_CLOUD_NAME: str | None = None
    CLOUDINARY_API_KEY: str | None = None
    CLOUDINARY_API_SECRET: str | None = None

    # ── Authentication / admin ──────────────────────────────────────
    # AUTH_REQUIRED gates admin mutation endpoints behind a valid admin JWT.
    # Keep False while the frontend admin UI has no login flow; flip to True
    # in production once ADMIN_USERNAME / ADMIN_PASSWORD / JWT_SECRET_KEY
    # are configured via environment variables.
    AUTH_REQUIRED: bool = False
    ADMIN_USERNAME: str | None = None
    ADMIN_PASSWORD: str | None = None
    JWT_SECRET_KEY: str | None = None
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24

    # ── Model ──────────────────────────────────────────────────────
    MODEL_PATH: str = "ml/pytorch/checkpoints/best_model.pth"
    MODEL_DEVICE: str | None = None  # None = auto (cuda if available)
    DEFAULT_TOP_K: int = 3

    # ── Security ────────────────────────────────────────────────────
    MAX_UPLOAD_SIZE_MB: int = 10
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_REQUESTS_PER_MINUTE: int = 30
    RATE_LIMIT_UPLOAD_PER_MINUTE: int = 20
    RATE_LIMIT_ADMIN_PER_MINUTE: int = 60
    RATE_LIMIT_AUTH_PER_MINUTE: int = 10
    SECURITY_HEADERS_ENABLED: bool = True

    # ── Image validation limits ─────────────────────────────────────
    MIN_IMAGE_DIMENSION: int = 20
    MAX_IMAGE_DIMENSION: int = 4096

    # ── Batch prediction limits ─────────────────────────────────────
    MAX_BATCH_FILES: int = 50
    MAX_BATCH_SIZE_MB: int = 50

    # ── Inference concurrency ───────────────────────────────────────
    # Caps concurrent forward passes to prevent torch intra-op thread
    # oversubscription on CPU. 0 = auto (half the cores).
    INFERENCE_MAX_CONCURRENCY: int = 0
    # Torch intra-op threads per forward pass. 0/None = auto
    # (half the cores). Tune together with INFERENCE_MAX_CONCURRENCY.
    TORCH_NUM_THREADS: int | None = None

    @field_validator("TORCH_NUM_THREADS", mode="before")
    @classmethod
    def _empty_int_falls_back_to_none(cls, value):
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("CONTACT_EMAIL", mode="before")
    @classmethod
    def _empty_email_falls_back_to_default(cls, value):
        if isinstance(value, str) and value.strip() == "":
            return "team@petinsight.ai"
        return value

    # ── URL fetching ────────────────────────────────────────────────
    URL_FETCH_TIMEOUT_SECONDS: float = 10.0
    URL_FETCH_MAX_MB: int = 10
    # SSRF guard: keep False in production. Only tests / trusted
    # environments fetch from private networks (localhost fixtures).
    URL_FETCH_ALLOW_PRIVATE: bool = False

    # ── Middleware / observability ──────────────────────────────────
    REQUEST_ID_HEADER: str = "X-Request-ID"
    GZIP_MIN_SIZE: int = 1000
    ENABLE_METRICS: bool = True
    METRICS_PATH: str = "/metrics"
    LOG_REQUEST_BODY: bool = False

    # ── OpenTelemetry (optional; SDK not bundled) ───────────────────
    OTEL_ENABLED: bool = False
    OTEL_SERVICE_NAME: str = "petinsight-api"
    OTEL_EXPORTER_OTLP_ENDPOINT: str = ""

    # ── Deployment ──────────────────────────────────────────────────
    SERVER_WORKERS: int = 2
    CONTACT_EMAIL: str = "team@petinsight.ai"
    LICENSE_NAME: str = "MIT"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )


settings = Settings()
