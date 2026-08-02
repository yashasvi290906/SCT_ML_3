"""PetInsight AI — production FastAPI entrypoint.

Serves the legacy root routes (backward compatibility) plus the
versioned production API under ``/api/v1`` with:

* trusted-host, CORS, security-header, request-id, metrics, gzip and
  request-logging middleware
* centralized exception handlers (v1 envelope for ``/api/v1`` paths)
* custom OpenAPI branding (logo, tag groups)

Run::

    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import base64

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from app.api import router as legacy_router
from app.api.v1 import v1_router
from app.core.config import settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import get_logger
from app.core.metrics import metrics_response
from app.core.middleware import (
    MetricsMiddleware,
    RequestContextMiddleware,
    SecurityHeadersMiddleware,
)
from app.middleware.log_request import LoggingMiddleware
from app.startup import lifespan

logger = get_logger("app")

# Global service instances initialized at startup (legacy contract —
# `from app.main import prediction_service` must keep working)
prediction_service = None

# ── OpenAPI branding ────────────────────────────────────────────────

TAGS_METADATA = [
    {
        "name": "Health (v1)",
        "description": "Liveness, readiness and health probes for orchestrators.",
    },
    {
        "name": "Metadata (v1)",
        "description": "Version, model info, breed knowledge and runtime config.",
    },
    {
        "name": "Prediction (v1)",
        "description": "Breed identification from uploads, URLs, base64 and batches.",
    },
    {
        "name": "Explainability (v1)",
        "description": "Grad-CAM / Grad-CAM++ / HiResCAM model explanations.",
    },
    {
        "name": "System (v1)",
        "description": "Prometheus metrics for scraping.",
    },
    {
        "name": "Health",
        "description": "Legacy health endpoints (kept for backward compatibility).",
    },
    {
        "name": "Prediction",
        "description": "Legacy prediction endpoints (kept for backward compatibility).",
    },
    {
        "name": "Explainability",
        "description": "Legacy explainability endpoint (kept for backward compatibility).",
    },
    {
        "name": "Breeds",
        "description": "Legacy breed knowledge endpoints.",
    },
    {
        "name": "Model",
        "description": "Legacy model metadata endpoint.",
    },
]

_LOGO_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='64' height='64' viewBox='0 0 64 64'>"
    "<rect width='64' height='64' rx='12' fill='#2563eb'/>"
    "<g fill='#ffffff'>"
    "<ellipse cx='24' cy='26' rx='7' ry='8'/>"
    "<ellipse cx='40' cy='26' rx='7' ry='8'/>"
    "<ellipse cx='17' cy='38' rx='5.5' ry='7'/>"
    "<ellipse cx='47' cy='38' rx='5.5' ry='7'/>"
    "<ellipse cx='32' cy='44' rx='6' ry='8'/>"
    "</g></svg>"
)


def custom_openapi(app: FastAPI):
    """Extend the generated OpenAPI schema with branding and docs metadata."""
    if app.openapi_schema:
        return app.openapi_schema
    schema = app._original_openapi()
    logo_uri = "data:image/svg+xml;base64," + base64.b64encode(_LOGO_SVG.encode("utf-8")).decode("ascii")
    schema["info"]["x-logo"] = {"url": logo_uri}
    schema["info"]["x-description-html"] = (
        "<p>Production inference API for <strong>PetInsight AI</strong>.</p>"
        f"<p>Versioned endpoints live under <code>{settings.API_V1_PREFIX}</code>.</p>"
    )
    app.openapi_schema = schema
    return schema


def create_app() -> FastAPI:
    """Build the FastAPI application (importable for tests)."""
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=settings.DESCRIPTION,
        lifespan=lifespan,
        openapi_tags=TAGS_METADATA,
        docs_url=settings.DOCS_URL,
        redoc_url=settings.REDOC_URL,
        openapi_url=settings.OPENAPI_URL,
        contact={"name": "PetInsight AI Team", "email": settings.CONTACT_EMAIL},
        license_info={"name": settings.LICENSE_NAME},
        servers=[{"url": "/", "description": "Current host"}],
    )

    # ── Middleware (outermost first) ────────────────────────────────
    if settings.TRUSTED_HOSTS and "*" not in settings.TRUSTED_HOSTS:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.TRUSTED_HOSTS))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[settings.REQUEST_ID_HEADER],
    )
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RequestContextMiddleware)
    if settings.ENABLE_METRICS:
        app.add_middleware(MetricsMiddleware)
    app.add_middleware(GZipMiddleware, minimum_size=settings.GZIP_MIN_SIZE)
    app.add_middleware(LoggingMiddleware)

    register_exception_handlers(app)

    # ── Routes ──────────────────────────────────────────────────────
    app.include_router(legacy_router)
    app.include_router(v1_router, prefix=settings.API_V1_PREFIX)

    # Root-level Prometheus metrics (probe-friendly; also under /api/v1)
    root_metrics = APIRouter(tags=["System (v1)"])

    @root_metrics.get(settings.METRICS_PATH, include_in_schema=False)
    def _metrics():
        if not settings.ENABLE_METRICS:
            from fastapi import HTTPException

            raise HTTPException(status_code=404, detail="Metrics are disabled")
        return metrics_response()

    app.include_router(root_metrics)

    app._original_openapi = app.openapi
    app.openapi = lambda: custom_openapi(app)  # type: ignore[method-assign]
    return app


app = create_app()
