"""Production ASGI middleware for PetInsight AI.

* :class:`RequestContextMiddleware` — assigns an ``X-Request-ID``
  (echoing the client-provided value when present, otherwise generating
  one), binds it to the logging contextvar and mirrors it on the response.
* :class:`SecurityHeadersMiddleware` — hardened response headers
  (CSP, frame options, nosniff, referrer policy, HSTS in production).
* :class:`MetricsMiddleware` — Prometheus request counters and latency
  histograms with URL templates (no per-request high cardinality).

All three are pure ASGI so streaming responses (CSV / ZIP downloads)
pass through untouched.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Callable, Awaitable

from app.core.config import settings
from app.core.logging import set_request_id
from app.core.metrics import (
    ERROR_COUNT,
    REQUEST_COUNT,
    REQUEST_DURATION,
)
from app.telemetry import trace_span

logger = logging.getLogger("petinsight.app")

ASGIReceive = Callable[[], Awaitable[dict[str, Any]]]
ASGISend = Callable[[dict[str, Any]], Awaitable[None]]


def path_template(scope: dict[str, Any]) -> str:
    """Map a request path to a low-cardinality label template.

    ``/api/v1/predict/batch`` stays as-is; numeric segments are collapsed
    to ``{id}`` so metric cardinality stays bounded.
    """
    path = scope.get("path", "/") or "/"
    if not path.startswith(settings.API_V1_PREFIX):
        return path
    segments = path.split("/")
    normalized: list[str] = []
    for segment in segments:
        if segment.isdigit():
            normalized.append("{id}")
        else:
            normalized.append(segment)
    return "/".join(normalized)


class RequestContextMiddleware:
    """Assign and propagate a request id across the whole request."""

    def __init__(self, app: Callable[[dict[str, Any], ASGIReceive, ASGISend], Awaitable[None]]) -> None:
        self.app = app

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        header_name = settings.REQUEST_ID_HEADER.lower()
        incoming = ""
        for name, value in scope.get("headers", []):
            if name.decode("latin-1").lower() == header_name:
                incoming = value.decode("latin-1", errors="replace").strip()
                break

        request_id = (incoming[:128] if incoming else "") or uuid.uuid4().hex
        set_request_id(request_id)

        headers: list[tuple[bytes, bytes]] = [
            (b"x-request-id", request_id.encode("latin-1")),
        ]

        async def send_wrapper(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                message["headers"] = list(message["headers"]) + headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            set_request_id("")


class SecurityHeadersMiddleware:
    """Apply hardened security headers to every HTTP response."""

    def __init__(self, app: Callable[[dict[str, Any], ASGIReceive, ASGISend], Awaitable[None]]) -> None:
        self.app = app
        self._headers: list[tuple[bytes, bytes]] = [
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"DENY"),
            (b"referrer-policy", b"strict-origin-when-cross-origin"),
            (b"x-xss-protection", b"1; mode=block"),
            (
                b"content-security-policy",
                b"default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            ),
            (
                b"permissions-policy",
                b"camera=(), microphone=(), geolocation=(), payment=(), usb=()",
            ),
        ]
        if settings.ENVIRONMENT.lower() == "production":
            self._headers.append((b"strict-transport-security", b"max-age=63072000; includeSubDomains; preload"))

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        if scope["type"] != "http" or not settings.SECURITY_HEADERS_ENABLED:
            await self.app(scope, receive, send)
            return

        async def send_wrapper(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                message["headers"] = list(message["headers"]) + self._headers
            await send(message)

        await self.app(scope, receive, send_wrapper)


class MetricsMiddleware:
    """Count and time HTTP requests with templated path labels."""

    def __init__(self, app: Callable[[dict[str, Any], ASGIReceive, ASGISend], Awaitable[None]]) -> None:
        self.app = app

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "GET")
        template = path_template(scope)
        start = time.perf_counter()
        status = 500

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message.get("status", 500)
            await send(message)

        span_attributes = {
            "http.request.method": method,
            "http.route": template,
            "server.address": "petinsight-api",
        }
        try:
            with trace_span("HTTP " + method, attributes=span_attributes):
                await self.app(scope, receive, send_wrapper)
        except Exception:
            status = 500
            ERROR_COUNT.labels(type="unhandled", path=template).inc()
            raise
        finally:
            REQUEST_COUNT.labels(method=method, path=template, status=str(status)).inc()
            REQUEST_DURATION.labels(method=method, path=template).observe(time.perf_counter() - start)
