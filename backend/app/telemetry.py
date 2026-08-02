"""Optional OpenTelemetry tracing hooks.

The application is Prometheus-first (see :mod:`app.core.metrics`), but
exposes drop-in OpenTelemetry tracing for deployments that want
distributed traces (e.g. a Honeycomb/Datadog/Grafana OTLP collector).

Enable with ``OTEL_ENABLED=true`` and an OTLP endpoint
(``OTEL_EXPORTER_OTLP_ENDPOINT``).  The SDK packages are *optional*:
when they are not installed (or OTel is disabled) every hook in this
module degrades to a no-op so the application runs unchanged.

Installing the SDK::

    pip install opentelemetry-sdk opentelemetry-exporter-otlp
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Iterator

from app.core.config import settings

logger = logging.getLogger("petinsight.telemetry")

_enabled = False
_tracer = None  # type: ignore[var-annotated]


def setup_otel() -> bool:
    """Initialise the OTel SDK if enabled and available.

    Returns ``True`` when tracing is active, ``False`` otherwise (logs
    the reason once at startup).
    """
    global _enabled, _tracer  # noqa: PLW0603
    if not settings.OTEL_ENABLED:
        return False
    try:
        from opentelemetry import trace  # type: ignore[import-not-found]
        from opentelemetry.sdk.resources import Resource  # type: ignore[import-not-found]
        from opentelemetry.sdk.trace import TracerProvider  # type: ignore[import-not-found]
        from opentelemetry.sdk.trace.export import BatchSpanProcessor  # type: ignore[import-not-found]
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # type: ignore[import-not-found]
            OTLPSpanExporter,
        )

        resource = Resource.create({"service.name": settings.OTEL_SERVICE_NAME})
        provider = TracerProvider(resource=resource)
        endpoint = settings.OTEL_EXPORTER_OTLP_ENDPOINT or None
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        trace.set_tracer_provider(provider)
        _tracer = trace.get_tracer("petinsight")
        _enabled = True
        logger.info("OpenTelemetry tracing enabled (endpoint=%s)", endpoint or "default OTLP")
        return True
    except ImportError:
        logger.warning(
            "OTEL_ENABLED=true but opentelemetry packages are not installed; "
            "install opentelemetry-sdk and opentelemetry-exporter-otlp to enable traces."
        )
        return False
    except Exception as exc:  # noqa: BLE001
        logger.error("OpenTelemetry initialisation failed: %s", exc, exc_info=True)
        return False


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[None]:
    """Open a trace span when tracing is active; no-op otherwise."""
    if not _enabled or _tracer is None:
        yield
        return
    with _tracer.start_as_current_span(name, attributes=attributes):
        yield
