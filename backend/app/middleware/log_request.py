"""Middleware that logs every API request with structured context.

Emits a single ``INFO`` record per request after the response is sent,
containing method, path, status code, duration, client IP, content
length, and query parameters.

Attach to the FastAPI app in ``main.py``::

    from app.middleware.log_request import LoggingMiddleware
    app.add_middleware(LoggingMiddleware)
"""

from __future__ import annotations

import time
from typing import Awaitable, Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.logging import get_logger

request_log = get_logger("request")


class LoggingMiddleware(BaseHTTPMiddleware):
    """Log every API request on completion."""

    SKIP_PATHS = {"/health", "/", "/version", "/startup-validation", "/favicon.svg"}

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        path = request.url.path
        if path in self.SKIP_PATHS:
            return await call_next(request)

        start = time.perf_counter()
        client_ip = request.client.host if request.client else "unknown"
        content_length = request.headers.get("content-length", 0)

        try:
            content_length = int(content_length)
        except (ValueError, TypeError):
            content_length = 0

        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000

        request_log.info(
            "%s %s → %d (%.1fms)",
            request.method,
            path,
            response.status_code,
            elapsed_ms,
            extra={
                "method": request.method,
                "path": path,
                "status": response.status_code,
                "duration_ms": round(elapsed_ms, 1),
                "client_ip": client_ip,
                "content_length": content_length,
                "query": str(request.url.query),
            },
        )

        return response
