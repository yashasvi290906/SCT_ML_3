"""Versioned system endpoints: /metrics."""

from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.core.metrics import metrics_response

router = APIRouter(tags=["System (v1)"])


@router.get(
    settings.METRICS_PATH,
    summary="Prometheus metrics",
    description="Prometheus exposition format for scraping. "
    "Disabled when ENABLE_METRICS=false.",
    include_in_schema=True,
)
def metrics():
    if not settings.ENABLE_METRICS:
        raise HTTPException(status_code=404, detail="Metrics are disabled")
    return metrics_response()
