"""Prometheus metrics for PetInsight AI.

A dedicated :class:`CollectorRegistry` avoids clobbering the default
registry used by libraries that self-export.  Instrumentation points:

* ``http_requests_total`` / ``http_request_duration_seconds`` — filled
  by :class:`app.core.middleware.MetricsMiddleware`.
* ``predictions_total`` — one per prediction (all entry points).
* ``errors_total`` — classified unhandled / app errors.
* ``model_info`` — model load state, exposed as a 0/1 gauge.

Render with :func:`metrics_response` (used by ``GET /metrics``).
"""

from __future__ import annotations

import time
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    CollectorRegistry,
    generate_latest,
)
from fastapi import Response

REGISTRY = CollectorRegistry(auto_describe=True)

REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests processed",
    ["method", "path", "status"],
    registry=REGISTRY,
)

REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    registry=REGISTRY,
)

PREDICTION_COUNT = Counter(
    "predictions_total",
    "Predictions served, by breed / recognition / entry point",
    ["breed", "recognized", "source"],
    registry=REGISTRY,
)

ERROR_COUNT = Counter(
    "errors_total",
    "Errors raised while serving requests",
    ["type", "path"],
    registry=REGISTRY,
)

INFERENCE_DURATION = Histogram(
    "inference_duration_seconds",
    "Model inference latency in seconds",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0),
    registry=REGISTRY,
)

MODEL_INFO = Gauge(
    "model_info",
    "Model load state (1 = loaded, 0 = not loaded)",
    ["model", "version", "backend", "device"],
    registry=REGISTRY,
)


def _safe_label(value: Any, fallback: str = "unknown") -> str:
    """Coerce a label value to a safe Prometheus label string."""
    if value is None:
        return fallback
    text = str(value).strip()
    return text if text else fallback


def record_prediction(
    breed: str,
    recognized: bool,
    source: str,
) -> None:
    """Increment the prediction counter for one prediction."""
    PREDICTION_COUNT.labels(
        breed=_safe_label(breed, "unknown"),
        recognized="true" if recognized else "false",
        source=_safe_label(source, "api"),
    ).inc()


def record_inference_duration(seconds: float) -> None:
    """Observe one inference latency sample."""
    INFERENCE_DURATION.observe(max(0.0, seconds))


def record_error(error_type: str, path: str) -> None:
    """Increment the classified error counter."""
    ERROR_COUNT.labels(type=_safe_label(error_type, "error"), path=_safe_label(path, "/")).inc()


def set_model_info(model: str, version: str, backend: str, device: str, loaded: bool) -> None:
    """Set the model state gauge (call at startup and on reload)."""
    MODEL_INFO.labels(
        model=_safe_label(model),
        version=_safe_label(version),
        backend=_safe_label(backend),
        device=_safe_label(device),
    ).set(1 if loaded else 0)


def metrics_response() -> Response:
    """Render the Prometheus exposition format."""
    return Response(
        content=generate_latest(REGISTRY),
        media_type=CONTENT_TYPE_LATEST,
    )


def start_timer() -> float:
    """Return a monotonic timestamp to feed :func:`stop_timer`."""
    return time.perf_counter()


def stop_timer(start: float) -> float:
    """Elapsed seconds since ``start`` (>= 0)."""
    return max(0.0, time.perf_counter() - start)
