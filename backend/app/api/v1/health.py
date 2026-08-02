"""Versioned health endpoints: /health, /ready, /live."""

import time
from datetime import datetime, timezone

from fastapi import APIRouter, Request

from app.core.config import settings
from app.core.dependencies import get_prediction_api
from app.core.exceptions import ModelNotReadyError
from app.database import db_manager
from app.schemas.v1.health import CheckResult, LiveResponse, ReadyResponse

router = APIRouter(tags=["Health (v1)"])

_STARTED_AT = time.monotonic()


def _uptime_seconds() -> float:
    return round(time.monotonic() - _STARTED_AT, 3)


@router.get(
    "/health",
    response_model=ReadyResponse,
    summary="Health check",
    description="Basic health of the service and its ML model. "
    "Always 200 when the process is up; model_loaded reflects readiness.",
)
def health(request: Request) -> ReadyResponse:
    service = get_prediction_api(request)
    checks = [
        CheckResult(
            check="model",
            status="pass" if service.loaded else "warn",
            detail=f"v{service.model_version} loaded" if service.loaded else "Model not loaded",
        )
    ]
    return ReadyResponse(
        status="ready" if service.loaded else "degraded",
        model_loaded=service.loaded,
        database_connected=db_manager.is_connected,
        device=service.device if service.loaded else None,
        uptime_seconds=_uptime_seconds(),
        checks=checks,
    )


@router.get(
    "/live",
    response_model=LiveResponse,
    summary="Liveness probe",
    description="Always responds 200 when the process is alive (no dependency checks).",
)
def live() -> LiveResponse:
    return LiveResponse(timestamp=datetime.now(timezone.utc).isoformat())


@router.get(
    "/ready",
    response_model=ReadyResponse,
    summary="Readiness probe",
    description="Returns 200 only when the ML model is loaded and the service can serve predictions.",
    responses={503: {"description": "Model not loaded"}},
)
def ready(request: Request) -> ReadyResponse:
    service = get_prediction_api(request)
    checks: list[CheckResult] = []
    if service.loaded:
        checks.append(CheckResult(check="model", status="pass", detail=f"v{service.model_version} loaded"))
    else:
        checks.append(CheckResult(check="model", status="fail", detail="Model not loaded"))
        raise ModelNotReadyError(message="Service is not ready: model not loaded")

    if db_manager.is_connected:
        checks.append(CheckResult(check="database", status="pass", detail="Connected"))
    elif settings.MONGODB_URI:
        checks.append(CheckResult(check="database", status="warn", detail="Configured but not connected"))
    else:
        checks.append(CheckResult(check="database", status="warn", detail="Not configured"))

    return ReadyResponse(
        status="ready",
        model_loaded=True,
        database_connected=db_manager.is_connected,
        device=service.device,
        uptime_seconds=_uptime_seconds(),
        checks=checks,
    )
