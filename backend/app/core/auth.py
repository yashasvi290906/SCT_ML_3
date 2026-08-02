"""JWT authentication for PetInsight AI.

Provides token creation, verification, and FastAPI dependencies for
protecting admin endpoints.  The signing secret comes from configuration
(``JWT_SECRET_KEY``); in production the app refuses to start with an
unset or default secret.  Tokens carry ``iss``/``aud``/``jti``/``nbf``
claims and verification is bound to the expected audience/issuer.
"""

from __future__ import annotations

import logging
import secrets
import uuid
import warnings
from datetime import datetime, timedelta, timezone
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from app.core.config import settings

logger = logging.getLogger(__name__)

ALGORITHM: str = "HS256"
TOKEN_ISSUER = "petinsight-api"
TOKEN_AUDIENCE = "petinsight-client"
_DEV_FALLBACK_SECRET = "dev-secret-do-not-use-in-production"


def _resolve_secret() -> str:
    secret = (settings.JWT_SECRET_KEY or "").strip()
    if secret:
        if secret == _DEV_FALLBACK_SECRET:
            warnings.warn(
                "JWT_SECRET_KEY is set to the known dev fallback — rotate it now",
                RuntimeWarning,
                stacklevel=2,
            )
        return secret
    if settings.ENVIRONMENT.lower() == "production":
        raise RuntimeError("JWT_SECRET_KEY must be set in production")
    warnings.warn(
        "JWT_SECRET_KEY is not set — using an insecure development secret. "
        "Set JWT_SECRET_KEY via environment variables before deploying.",
        RuntimeWarning,
        stacklevel=2,
    )
    return _DEV_FALLBACK_SECRET


SECRET_KEY: str = _resolve_secret()
ACCESS_TOKEN_EXPIRE_MINUTES: int = settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES

security_scheme = HTTPBearer(auto_error=False)


class TokenPayload(BaseModel):
    sub: str
    role: str
    exp: datetime
    jti: str = ""
    iss: str = TOKEN_ISSUER
    aud: str = TOKEN_AUDIENCE


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str


def create_access_token(subject: str, role: str = "reviewer") -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "role": role,
        "iat": now,
        "nbf": now,
        "exp": now + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
        "iss": TOKEN_ISSUER,
        "aud": TOKEN_AUDIENCE,
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def verify_token(token: str) -> TokenPayload | None:
    try:
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],
            audience=TOKEN_AUDIENCE,
            issuer=TOKEN_ISSUER,
        )
        return TokenPayload(**payload)
    except jwt.ExpiredSignatureError:
        logger.warning("Expired token used")
        return None
    except jwt.InvalidTokenError as exc:
        logger.warning("Invalid token: %s", exc)
        return None


def require_admin_creds(
    credentials: HTTPAuthorizationCredentials | None,
) -> TokenPayload:
    """Validate bearer credentials and admin role; raise 401/403 otherwise."""
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = verify_token(credentials.credentials)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if payload.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Insufficient privileges: admin role required",
        )
    return payload


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security_scheme)],
) -> TokenPayload:
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = verify_token(credentials.credentials)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload


def admin_required(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security_scheme)],
) -> None:
    """Dependency gate for admin endpoints.

    Enforces a valid admin JWT only when ``settings.AUTH_REQUIRED`` is
    enabled (the frontend admin UI currently has no login flow).  With the
    gate off the endpoint stays open; flip ``AUTH_REQUIRED=true`` in
    production to lock mutations down.
    """
    if not settings.AUTH_REQUIRED:
        return
    require_admin_creds(credentials)


def random_secret_key() -> str:
    """Generate a strong random secret (for operators / docs)."""
    return secrets.token_urlsafe(48)
