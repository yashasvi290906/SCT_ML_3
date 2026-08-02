"""Authentication hardening tests.

Covers the rewritten auth layer: environment-driven credentials,
timing-safe login, the 503 unconfigured path, the ``AUTH_REQUIRED``
admin gate (on/off), JWT claim verification, and the login rate limit.
"""

from __future__ import annotations

import datetime

import jwt
import pytest
from fastapi.testclient import TestClient

from app.core.auth import SECRET_KEY, TOKEN_AUDIENCE, TOKEN_ISSUER
from app.core.config import settings
from app.main import app
from app.middleware import rate_limit as rate_limit_module

client = TestClient(app)

DEV_USER = "admin"
DEV_PASS = "admin123"


@pytest.fixture(autouse=True)
def _reset_rate_limits():
    rate_limit_module.rate_limit_store.reset("testclient")
    yield
    rate_limit_module.rate_limit_store.reset("testclient")


def _login(username: str, password: str):
    return client.post("/auth/login", json={"username": username, "password": password})


# ── Login ────────────────────────────────────────────────────────────


def test_login_success_returns_token():
    resp = _login(DEV_USER, DEV_PASS)
    assert resp.status_code == 200
    body = resp.json()
    assert body["role"] == "admin"
    assert body["username"] == DEV_USER
    payload = jwt.decode(
        body["access_token"],
        SECRET_KEY,
        algorithms=["HS256"],
        audience=TOKEN_AUDIENCE,
        issuer=TOKEN_ISSUER,
    )
    assert payload["iss"] == TOKEN_ISSUER
    assert payload["aud"] == TOKEN_AUDIENCE
    assert payload["jti"]
    assert payload["nbf"] <= payload["iat"]


def test_login_wrong_password_rejected():
    resp = _login(DEV_USER, "wrong-password")
    assert resp.status_code == 401
    assert "Invalid username or password" in resp.json()["detail"]


def test_login_unknown_user_rejected():
    resp = _login("nobody", "whatever")
    assert resp.status_code == 401


def test_login_unconfigured_in_production_returns_503(monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "ADMIN_USERNAME", None)
    monkeypatch.setattr(settings, "ADMIN_PASSWORD", None)
    resp = _login(DEV_USER, DEV_PASS)
    assert resp.status_code == 503


def test_login_rate_limited():
    for _ in range(10):
        assert _login(DEV_USER, DEV_PASS).status_code == 200
    resp = _login(DEV_USER, DEV_PASS)
    assert resp.status_code == 429


# ── Admin gate ───────────────────────────────────────────────────────


def _admin_mutation(headers: dict | None = None):
    return client.post(
        "/admin/contributions/000000000000000000000000/approve",
        json={"reviewer": "admin"},
        headers=headers,
    )


def test_admin_gate_off_by_default_allows_open_access():
    """AUTH_REQUIRED defaults to False (frontend admin UI has no login)."""
    resp = _admin_mutation()
    assert resp.status_code not in (401, 403)


def test_admin_gate_enabled_requires_token(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_REQUIRED", True)
    resp = _admin_mutation()
    assert resp.status_code == 401


def test_admin_gate_enabled_accepts_valid_token(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_REQUIRED", True)
    token = _login(DEV_USER, DEV_PASS).json()["access_token"]
    resp = _admin_mutation(headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code != 401
    assert resp.status_code != 403


def test_admin_gate_rejects_non_admin_role(monkeypatch):
    from app.core.auth import create_access_token

    monkeypatch.setattr(settings, "AUTH_REQUIRED", True)
    token = create_access_token(subject="reviewer-bot", role="reviewer")
    resp = _admin_mutation(headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 403


def test_admin_gate_rejects_forged_token(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_REQUIRED", True)
    resp = _admin_mutation(
        headers={"Authorization": "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJhZG1pbiJ9.invalid"}
    )
    assert resp.status_code == 401


def test_admin_gate_rejects_expired_token(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_REQUIRED", True)
    past = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=1)
    payload = {
        "sub": "admin",
        "role": "admin",
        "iat": past,
        "nbf": past,
        "exp": past + datetime.timedelta(minutes=5),
        "iss": TOKEN_ISSUER,
        "aud": TOKEN_AUDIENCE,
        "jti": "expired",
    }
    token = jwt.encode(payload, SECRET_KEY, algorithm="HS256")
    resp = _admin_mutation(headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 401
