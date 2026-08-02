"""FastAPI dependency-injection helpers.

Services are created once at startup and stored on ``app.state`` by
:mod:`app.startup`.  Every dependency below falls back to a lazily
created process-wide singleton when ``app.state`` is not populated
(e.g. unit tests that construct ``TestClient`` without the lifespan
context manager) — mirroring the legacy ``_get_service()`` pattern.
"""

from __future__ import annotations

from typing import Any, Callable

from fastapi import Request

from app.core.config import settings
from app.core.exceptions import RateLimitError
from app.core.logging import get_request_id
from app.middleware.rate_limit import RateLimiter

# ── Service accessors ──────────────────────────────────────────────


def _state(app: Any, key: str):
    """Read a service from app.state (falls back to None)."""
    return getattr(app.state, key, None)


_lazy_prediction_api = None
_lazy_explain_api = None
_lazy_knowledge = None


def get_prediction_api(request: Request):
    """Return the v1 prediction service (startup singleton or lazy)."""
    service = _state(request.app, "prediction_api")
    if service is not None:
        return service
    global _lazy_prediction_api
    if _lazy_prediction_api is None:
        from app.services.api.prediction import PredictionApiService

        _lazy_prediction_api = PredictionApiService()
    return _lazy_prediction_api


def get_explain_api(request: Request):
    """Return the v1 explainability service (startup singleton or lazy)."""
    service = _state(request.app, "explain_api")
    if service is not None:
        return service
    global _lazy_explain_api
    if _lazy_explain_api is None:
        from app.services.api.explain import ExplainApiService

        _lazy_explain_api = ExplainApiService()
    return _lazy_explain_api


def get_knowledge(request: Request):
    """Return the breed knowledge service (startup singleton or lazy)."""
    service = _state(request.app, "knowledge")
    if service is not None:
        return service
    global _lazy_knowledge
    if _lazy_knowledge is None:
        from app.services.breed_knowledge import BreedKnowledgeService

        _lazy_knowledge = BreedKnowledgeService()
    return _lazy_knowledge


def get_current_request_id(request: Request) -> str:
    """Request id from the middleware context ('' if none)."""
    rid = get_request_id()
    return rid or request.headers.get(settings.REQUEST_ID_HEADER, "")


# ── Rate limiting ──────────────────────────────────────────────────


def _client_key(request: Request) -> str:
    """Best-effort client identity for rate limiting.

    Prefers the transport peer address (which is the real client IP when
    running behind a proxy with ``--proxy-headers`` /
    ``proxy_allow_ips`` configured).  The ``X-Forwarded-For`` header is
    only trusted when the peer is localhost (proxy on same host); it is
    validated as an IP to avoid garbage/spoofed keys.
    """
    peer = request.client.host if request.client is not None else None
    if peer:
        if request.headers.get("x-forwarded-for") and peer in ("127.0.0.1", "::1", "localhost"):
            return _validated_xff(request.headers["x-forwarded-for"]) or peer
        return peer
    return _validated_xff(request.headers.get("x-forwarded-for", "")) or "unknown"


def _validated_xff(header: str) -> str | None:
    """Return the first syntactically valid IP from an XFF header."""
    import ipaddress

    for part in header.split(","):
        candidate = part.strip()
        try:
            ipaddress.ip_address(candidate)
            return candidate
        except ValueError:
            continue
    return None


def make_rate_limiter(limiter: RateLimiter, limit_setting: int) -> Callable[[Request], None]:
    """Build a dependency that enforces *limiter* with a configurable limit.

    The limit is re-read from *limit_setting* on every call so
    configuration changes apply without a restart.  Returns a 429
    (:class:`RateLimitError`) with a ``Retry-After`` header when the
    client exceeds the window.
    """

    def dependency(request: Request) -> None:
        if not settings.RATE_LIMIT_ENABLED:
            return
        limiter.max_requests = limit_setting
        result = limiter.check(_client_key(request))
        if not result.allowed:
            raise RateLimitError(
                message=f"Rate limit exceeded. Limit: {result.limit} requests per minute",
                retry_after=result.retry_after_seconds,
            )

    return dependency


def _check(limiter: RateLimiter, limit_setting: int, request: Request) -> None:
    """Shared rate-limit check body."""
    if not settings.RATE_LIMIT_ENABLED:
        return
    limiter.max_requests = limit_setting
    result = limiter.check(_client_key(request))
    if not result.allowed:
        raise RateLimitError(
            message=f"Rate limit exceeded. Limit: {result.limit} requests per minute",
            retry_after=result.retry_after_seconds,
        )


def predict_rate_limit(request: Request) -> None:
    """30 req/min per IP for single-image prediction endpoints."""
    from app.middleware.rate_limit import predict_limiter

    _check(predict_limiter, settings.RATE_LIMIT_REQUESTS_PER_MINUTE, request)


def upload_rate_limit(request: Request) -> None:
    """20 req/min per IP for batch / explainability uploads."""
    from app.middleware.rate_limit import upload_limiter

    _check(upload_limiter, settings.RATE_LIMIT_UPLOAD_PER_MINUTE, request)


def auth_rate_limit(request: Request) -> None:
    """10 req/min per IP for authentication attempts (brute-force guard)."""
    from app.middleware.rate_limit import auth_limiter

    _check(auth_limiter, settings.RATE_LIMIT_AUTH_PER_MINUTE, request)


def admin_rate_limit(request: Request) -> None:
    """60 req/min per IP for admin mutation endpoints."""
    from app.middleware.rate_limit import admin_limiter

    _check(admin_limiter, settings.RATE_LIMIT_ADMIN_PER_MINUTE, request)
