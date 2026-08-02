from fastapi import APIRouter

from app.core.config import settings
from app.database import db_manager
from app.schemas.health import (
    HealthResponse,
    RootResponse,
    StartupValidation,
    VersionResponse,
)
from app.services.cloudinary import cloudinary_service

router = APIRouter(tags=["Health"])


@router.get("/", response_model=RootResponse, summary="Root welcome")
def root():
    return RootResponse(
        message=f"{settings.APP_NAME} Backend is Running",
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
    )


@router.get("/health", response_model=HealthResponse, summary="Health check")
def health():
    return HealthResponse(status="healthy")


@router.get("/startup-validation", response_model=StartupValidation, summary="Deep startup validation")
def startup_validation():
    """Deep validation combining model readiness, database connectivity, and configuration.

    Returns ``pass`` / ``fail`` / ``degraded`` status so deployment
    health checks can verify the service is fully operational.
    """
    checks: list[dict] = []

    # ── Model check ─────────────────────────────────────────────────
    model_loaded = False
    model_version = ""
    try:
        from app.main import prediction_service
        ps = prediction_service
        if ps is not None and ps._loaded:
            model_loaded = True
            model_version = ps.metadata.get("version", "unknown")
            checks.append({"check": "model", "status": "pass", "detail": f"v{model_version} loaded"})
        else:
            checks.append({"check": "model", "status": "warn", "detail": "No model loaded (train or wait)"})
    except Exception as exc:
        checks.append({"check": "model", "status": "fail", "detail": str(exc)})

    # ── Database check ─────────────────────────────────────────────
    db_connected = False
    db_name = settings.MONGODB_DB_NAME
    try:
        if db_manager.is_connected:
            db_connected = True
            checks.append({"check": "database", "status": "pass", "detail": f"Connected to {db_name}"})
        elif settings.MONGODB_URI:
            checks.append({"check": "database", "status": "warn", "detail": "URI set but not connected"})
        else:
            checks.append({"check": "database", "status": "warn", "detail": "Not configured (MONGODB_URI unset)"})
    except Exception as exc:
        checks.append({"check": "database", "status": "fail", "detail": str(exc)})

    # ── Cloudinary check ──────────────────────────────────────────
    cloud_configured = cloudinary_service.is_configured
    if cloud_configured:
        checks.append({"check": "cloudinary", "status": "pass", "detail": f"Cloud: {settings.CLOUDINARY_CLOUD_NAME}"})
    else:
        checks.append({"check": "cloudinary", "status": "warn", "detail": "Not configured — uploads use local paths"})

    # ── Overall status ─────────────────────────────────────────────
    failures = [c for c in checks if c["status"] == "fail"]
    warnings = [c for c in checks if c["status"] == "warn"]

    if failures:
        overall = "fail"
    elif warnings:
        overall = "degraded"
    else:
        overall = "pass"

    return StartupValidation(
        status=overall,
        model_loaded=model_loaded,
        database_connected=db_connected,
        model_version=model_version,
        database_name=db_name,
        environment=settings.ENVIRONMENT,
        checks=checks,
    )


@router.get("/version", response_model=VersionResponse, summary="Version info")
def version():
    return VersionResponse(
        name=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=settings.DESCRIPTION,
        environment=settings.ENVIRONMENT,
    )
