"""Centralized structured logging for PetInsight AI.

All application logging flows through this module.  It provides:

* A **JSON formatter** that emits structured log records parsable by
  log aggregators (ELK, Datadog, Splunk, etc.).
* **Named loggers** for each domain (request, prediction, contribution,
  model, database) so logs can be filtered in production.
* A **request logging middleware** that captures method, path, status,
  duration, client IP, and content length for every API call.

Usage::

    from app.core.logging import get_logger

    log = get_logger("prediction")
    log.info("Prediction complete", extra={"breed": "Persian Cat", "confidence": 0.92})

In production, set ``STRUCTURED_LOG=true`` in your ``.env`` to switch from
human-readable console output to newline-delimited JSON.
"""

from __future__ import annotations

import json
import logging
import time
from contextvars import ContextVar
from typing import Any

from app.core.config import settings

# ── Request correlation ────────────────────────────────────────────
# Populated by RequestContextMiddleware so every log record emitted
# while handling a request carries the same request id.  ContextVars
# propagate into asyncio tasks and threadpool workers automatically.

REQUEST_ID_CTX: ContextVar[str] = ContextVar("request_id", default="")


def set_request_id(request_id: str) -> None:
    """Bind a request id to the current async/task context."""
    REQUEST_ID_CTX.set(request_id)


def get_request_id() -> str:
    """Return the request id bound to the current context ("" if none)."""
    return REQUEST_ID_CTX.get()

# ── Logger name registry ───────────────────────────────────────────

LOGGER_NAMES = {
    "app": "petinsight.app",
    "request": "petinsight.request",
    "prediction": "petinsight.prediction",
    "contribution": "petinsight.contribution",
    "model": "petinsight.model",
    "database": "petinsight.database",
    "retrain": "petinsight.retrain",
    "security": "petinsight.security",
}


def get_logger(name: str) -> logging.Logger:
    """Get a structured logger by short name.

    Accepted names: ``app``, ``request``, ``prediction``, ``contribution``,
    ``model``, ``database``, ``retrain``, ``security``.
    """
    fqn = LOGGER_NAMES.get(name, f"petinsight.{name}")
    return logging.getLogger(fqn)


# ── Structured JSON formatter ──────────────────────────────────────


class StructuredFormatter(logging.Formatter):
    """Emit log records as newline-delimited JSON objects.

    Every record includes ``timestamp``, ``level``, ``logger``, and
    ``message``.  Extra keyword arguments passed to the log call are
    included as top-level keys.

    Example output (reformatted for readability)::

        {
          "timestamp": "2026-07-29T14:30:00+00:00",
          "level": "INFO",
          "logger": "petinsight.prediction",
          "message": "Prediction complete",
          "breed": "Persian Cat",
          "confidence": 0.92,
          "inference_ms": 45.2
        }
    """

    def format(self, record: logging.LogRecord) -> str:
        base = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Include extra kwargs passed via ``extra={...}``
        extras = {
            k: v for k, v in record.__dict__.items()
            if k not in (
                "args", "asctime", "created", "exc_info", "exc_text",
                "filename", "funcName", "levelname", "levelno", "lineno",
                "message", "module", "msecs", "msg", "name", "pathname",
                "process", "processName", "relativeCreated", "stack_info",
                "thread", "threadName",
            )
        }
        base.update(extras)

        # Correlate every record with the active request id
        request_id = REQUEST_ID_CTX.get()
        if request_id and "request_id" not in base:
            base["request_id"] = request_id

        if record.exc_info and record.exc_info[1]:
            base["exception"] = str(record.exc_info[1])

        return json.dumps(base, default=str)


class ReadableFormatter(logging.Formatter):
    """Human-readable console formatter (used in development).

    Format: ``2026-07-29T14:30:00 [INFO] petinsight.prediction: Prediction complete  breed=Persian Cat confidence=0.92``
    """

    def format(self, record: logging.LogRecord) -> str:
        ts = self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z")
        extras = {
            k: v for k, v in record.__dict__.items()
            if k not in (
                "args", "asctime", "created", "exc_info", "exc_text",
                "filename", "funcName", "levelname", "levelno", "lineno",
                "message", "module", "msecs", "msg", "name", "pathname",
                "process", "processName", "relativeCreated", "stack_info",
                "thread", "threadName",
            )
        }
        suffix = "  " + " ".join(f"{k}={v}" for k, v in extras.items()) if extras else ""
        request_id = REQUEST_ID_CTX.get()
        if request_id:
            suffix = f"{suffix}  request_id={request_id}".rstrip() if extras else f"  request_id={request_id}"
        return f"{ts} [{record.levelname}] {record.name}: {record.getMessage()}{suffix}"


# ── Initialisation ─────────────────────────────────────────────────


def configure_logging() -> None:
    """Set up the root logger with structured formatting.

    Call once during application startup (currently in ``main.py``
    ``lifespan``).
    """
    use_structured = getattr(settings, "STRUCTURED_LOG", False)
    formatter: logging.Formatter = StructuredFormatter() if use_structured else ReadableFormatter()

    handler = logging.StreamHandler()
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(getattr(logging, settings.LOG_LEVEL, logging.INFO))
    # Remove any pre-existing handlers (e.g. from uvicorn)
    for h in root.handlers[:]:
        root.removeHandler(h)
    root.addHandler(handler)

    # Suppress noisy third-party loggers
    for noisy in ("uvicorn.access", "watchfiles.main"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Ensure all petinsight.* loggers propagate to root
    for name in LOGGER_NAMES.values():
        logging.getLogger(name).propagate = True


# ── Structured log helpers ─────────────────────────────────────────


def log_prediction(
    breed: str,
    confidence: float,
    recognized: bool,
    inference_ms: float,
    **kwargs: Any,
) -> None:
    """Log a prediction event with structured fields."""
    log = get_logger("prediction")
    log.info(
        "Prediction: %s (%.1f%%) %s",
        breed, confidence * 100, "recognized" if recognized else "unrecognized",
        extra={
            "breed": breed,
            "confidence": round(confidence, 4),
            "recognized": recognized,
            "inference_ms": round(inference_ms, 1),
            **kwargs,
        },
    )


def log_contribution(
    contribution_id: str,
    contribution_type: str,
    breed_name: str,
    image_count: int,
    **kwargs: Any,
) -> None:
    """Log a contribution event with structured fields."""
    log = get_logger("contribution")
    log.info(
        "Contribution %s: type=%s breed=%s images=%d",
        contribution_id, contribution_type, breed_name, image_count,
        extra={
            "contribution_id": contribution_id,
            "type": contribution_type,
            "breed": breed_name,
            "image_count": image_count,
            **kwargs,
        },
    )


def log_model_event(
    event: str,
    version: str,
    **kwargs: Any,
) -> None:
    """Log a model lifecycle event (load, train, deploy, etc.)."""
    log = get_logger("model")
    log.info(
        "Model %s: v%s", event, version,
        extra={"event": event, "version": version, **kwargs},
    )


def log_database_event(
    event: str,
    collection: str,
    **kwargs: Any,
) -> None:
    """Log a database operation event."""
    log = get_logger("database")
    extra: dict[str, Any] = {"event": event, "collection": collection}
    extra.update(kwargs)
    if event in ("error", "connection_failed"):
        log.error("DB %s on %s", event, collection, extra=extra)
    else:
        log.info("DB %s on %s", event, collection, extra=extra)


def log_security_event(
    event: str,
    detail: str,
    **kwargs: Any,
) -> None:
    """Log a security-relevant event (validation failure, etc.)."""
    log = get_logger("security")
    log.warning(
        "Security: %s — %s", event, detail,
        extra={"event": event, "detail": detail, **kwargs},
    )
