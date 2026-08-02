"""Authentication endpoints for PetInsight AI.

Provides a login endpoint that returns a JWT token.  Credentials come
from configuration (``ADMIN_USERNAME`` / ``ADMIN_PASSWORD``); a
development fallback exists for local runs and emits a warning.
Comparisons are timing-safe (digest comparison), login is rate limited,
and a dummy comparison keeps response times uniform for unknown users.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import warnings

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.core.auth import TokenResponse, create_access_token
from app.core.config import settings
from app.core.dependencies import auth_rate_limit

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Authentication"])

_DEV_ADMIN_USERNAME = "admin"
_DEV_ADMIN_PASSWORD = "admin123"


def _admin_credentials() -> tuple[str, str] | None:
    """Resolve admin credentials from configuration.

    Returns ``None`` when neither env credentials nor the dev fallback
    are available.  The dev fallback only applies outside production and
    emits a warning.
    """
    username = (settings.ADMIN_USERNAME or "").strip()
    password = settings.ADMIN_PASSWORD or ""
    if username and password:
        return username, password
    if settings.ENVIRONMENT.lower() == "production":
        return None
    warnings.warn(
        "ADMIN_USERNAME / ADMIN_PASSWORD are not set — using the development "
        "credentials. Configure them via environment variables before deploying.",
        RuntimeWarning,
        stacklevel=2,
    )
    return _DEV_ADMIN_USERNAME, _DEV_ADMIN_PASSWORD


def _digest(value: str) -> bytes:
    """Deterministic 32-byte digest used for timing-safe comparison."""
    return hashlib.sha256(value.encode("utf-8")).digest()


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=100)
    password: str = Field(..., min_length=1, max_length=256)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    username: str


@router.post(
    "/auth/login",
    response_model=LoginResponse,
    summary="Authenticate and receive JWT token",
    responses={
        401: {"description": "Invalid credentials"},
        429: {"description": "Rate limit exceeded"},
        503: {"description": "Authentication not configured"},
    },
)
def login(body: LoginRequest, request: Request) -> LoginResponse:
    auth_rate_limit(request)

    credentials = _admin_credentials()
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is not configured",
        )
    expected_user, expected_pass = credentials

    # Timing-safe: always compare digests, even for unknown usernames.
    user_match = hmac.compare_digest(
        _digest(body.username), _digest(expected_user)
    )
    pass_match = hmac.compare_digest(
        _digest(body.password), _digest(expected_pass)
    )
    if not (user_match and pass_match):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    token = create_access_token(subject=body.username, role="admin")
    return LoginResponse(
        access_token=token,
        role="admin",
        username=body.username,
    )
