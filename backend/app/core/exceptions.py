"""Centralized exception handling for PetInsight AI.

All unhandled exceptions are caught and mapped to user-friendly JSON
responses.  Stack traces are logged server-side but **never** exposed
to the client.

Two response shapes are emitted depending on the request path:

* Legacy routes (outside ``/api/v1``) keep FastAPI's ``{"detail": ...}``
  shape for frontend compatibility.
* Versioned routes (under ``/api/v1``) use the production envelope
  ``{"success": false, "error": {"code": ..., "message": ...}}``.

Usage in ``main.py``::

    from app.core.exceptions import register_exception_handlers
    register_exception_handlers(app)
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger("app")


class AppError(Exception):
    """Base application error with a user-safe message."""

    code: str = "internal_error"

    def __init__(
        self,
        message: str = "An unexpected error occurred",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail: str | None = None,
        code: str | None = None,
    ) -> None:
        self.message = message
        self.status_code = status_code
        self.detail = detail or message
        self.code = code or self.code
        super().__init__(self.message)


class ValidationError(AppError):
    """Raised when user input fails validation."""

    code = "validation_error"

    def __init__(self, message: str = "Validation failed", detail: str | None = None) -> None:
        super().__init__(message=message, status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=detail)


class BadRequestError(AppError):
    """Raised for malformed or unacceptable requests."""

    code = "bad_request"

    def __init__(self, message: str = "Bad request", detail: str | None = None) -> None:
        super().__init__(message=message, status_code=status.HTTP_400_BAD_REQUEST, detail=detail)


class ImageValidationError(AppError):
    """Raised when an uploaded image fails validation."""

    code = "invalid_image"

    def __init__(self, message: str = "Invalid image", detail: str | None = None) -> None:
        super().__init__(message=message, status_code=status.HTTP_400_BAD_REQUEST, detail=detail)


class FileTooLargeError(AppError):
    """Raised when an uploaded file exceeds the size limit."""

    code = "file_too_large"

    def __init__(self, message: str = "File too large", detail: str | None = None) -> None:
        super().__init__(message=message, status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=detail)


class BatchTooLargeError(AppError):
    """Raised when a batch request exceeds the file count or byte limit."""

    code = "batch_too_large"

    def __init__(self, message: str = "Batch too large", detail: str | None = None) -> None:
        super().__init__(message=message, status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=detail)


class RateLimitError(AppError):
    """Raised when a client exceeds the allowed request rate."""

    code = "rate_limited"

    def __init__(self, message: str = "Too many requests", detail: str | None = None, retry_after: float = 60.0) -> None:
        self.retry_after = retry_after
        super().__init__(message=message, status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=detail)


class UrlFetchError(AppError):
    """Raised when a remote image URL cannot be fetched or validated."""

    code = "url_fetch_failed"

    def __init__(self, message: str = "Failed to fetch image from URL", detail: str | None = None) -> None:
        super().__init__(message=message, status_code=status.HTTP_502_BAD_GATEWAY, detail=detail)


class ModelNotReadyError(AppError):
    """Raised when the ML model is not loaded."""

    code = "model_unavailable"

    def __init__(self, message: str = "Model not available", detail: str | None = None) -> None:
        super().__init__(message=message, status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)


class DatabaseNotAvailableError(AppError):
    """Raised when the database connection is not configured."""

    code = "database_unavailable"

    def __init__(self, message: str = "Database not available", detail: str | None = None) -> None:
        super().__init__(message=message, status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)


# ── Response builders ──────────────────────────────────────────────

_LEGACY_CODE_BY_STATUS: dict[int, str] = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "file_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    502: "bad_gateway",
    503: "service_unavailable",
}


def is_v1_request(request: Request) -> bool:
    """True when the request targets the versioned production API."""
    return request.url.path.startswith(settings.API_V1_PREFIX)


def _build_error_response(
    status_code: int,
    message: str,
    request: Request,
    code: str | None = None,
) -> JSONResponse:
    """Build an error JSON response matching the API generation."""
    if is_v1_request(request):
        error_code = code or _LEGACY_CODE_BY_STATUS.get(status_code, "error")
        return JSONResponse(
            status_code=status_code,
            content={"success": False, "error": {"code": error_code, "message": message}},
        )
    # Legacy shape — matches FastAPI's default for frontend compatibility
    return JSONResponse(
        status_code=status_code,
        content={"detail": message},
    )


# ── Handlers ───────────────────────────────────────────────────────


async def _app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    logger.warning(
        "Application error",
        extra={"status_code": exc.status_code, "code": exc.code, "detail": exc.detail, "path": request.url.path},
    )
    headers: dict[str, str] = {}
    if isinstance(exc, RateLimitError):
        headers["Retry-After"] = str(int(exc.retry_after))
    response = _build_error_response(exc.status_code, exc.detail or exc.message, request, code=exc.code)
    for key, value in headers.items():
        response.headers[key] = value
    return response


async def _validation_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle FastAPI's built-in RequestValidationError."""
    from fastapi.exceptions import RequestValidationError

    if isinstance(exc, RequestValidationError):
        errors = exc.errors()
        logger.warning("Validation error", extra={"errors": errors, "path": request.url.path})
        messages = []
        for e in errors[:5]:
            loc = " → ".join(str(p) for p in e.get("loc", []))
            msg = e.get("msg", "")
            messages.append(f"{loc}: {msg}" if loc else msg)
        detail = "; ".join(messages) if messages else "Validation failed"
        return _build_error_response(status.HTTP_422_UNPROCESSABLE_ENTITY, detail, request)

    return await _generic_exception_handler(request, exc)


async def _http_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle FastAPI's built-in HTTPException."""
    from fastapi import HTTPException

    if isinstance(exc, HTTPException):
        logger.info(
            "HTTP exception",
            extra={"status_code": exc.status_code, "detail": exc.detail, "path": request.url.path},
        )
        return _build_error_response(exc.status_code, str(exc.detail), request)

    return await _generic_exception_handler(request, exc)


async def _generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all for unexpected errors.

    The full traceback is logged server-side; the client receives a
    safe, generic message with zero implementation details.
    """
    logger.exception("Unhandled exception", extra={"method": request.method, "path": request.url.path})
    return _build_error_response(
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "An internal server error occurred. Please try again later.",
        request,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register all custom exception handlers on the FastAPI app.

    Call this once during app initialisation::

        register_exception_handlers(app)
    """
    from fastapi.exceptions import HTTPException, RequestValidationError

    app.add_exception_handler(AppError, _app_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_exception_handler)
    app.add_exception_handler(HTTPException, _http_exception_handler)
    app.add_exception_handler(Exception, _generic_exception_handler)

    logger.debug(
        "Exception handlers registered",
        extra={"handlers": ["AppError", "RequestValidationError", "HTTPException", "Exception"]},
    )
