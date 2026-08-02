"""Regression tests for Settings env parsing (pydantic-settings)."""

import pytest

from app.core.config import Settings


def test_defaults_apply_without_env():
    s = Settings(_env_file=None)
    assert s.TRUSTED_HOSTS == ["*"]
    assert s.CORS_ORIGINS == ["http://localhost:3000"]


def test_json_array_env_is_parsed(monkeypatch):
    monkeypatch.setenv("TRUSTED_HOSTS", '["api.example.com","www.example.com"]')
    s = Settings(_env_file=None)
    assert s.TRUSTED_HOSTS == ["api.example.com", "www.example.com"]


def test_empty_json_field_falls_back_to_default(monkeypatch):
    # `TRUSTED_HOSTS=` in .env must not crash startup (json.loads("") error).
    monkeypatch.setenv("TRUSTED_HOSTS", "")
    s = Settings(_env_file=None)
    assert s.TRUSTED_HOSTS == ["*"]


def test_empty_cors_origins_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "")
    s = Settings(_env_file=None)
    assert s.CORS_ORIGINS == ["http://localhost:3000"]


def test_partial_empty_mixed_with_other_env(monkeypatch):
    monkeypatch.setenv("TRUSTED_HOSTS", "")
    monkeypatch.setenv("CORS_ORIGINS", '["http://localhost:3000"]')
    monkeypatch.setenv("MONGODB_DB_NAME", "petinsight_test")
    s = Settings(_env_file=None)
    assert s.TRUSTED_HOSTS == ["*"]
    assert s.CORS_ORIGINS == ["http://localhost:3000"]
    assert s.MONGODB_DB_NAME == "petinsight_test"


def test_comma_separated_hosts_are_accepted(monkeypatch):
    monkeypatch.setenv("TRUSTED_HOSTS", "api.example.com, www.example.com")
    s = Settings(_env_file=None)
    assert s.TRUSTED_HOSTS == ["api.example.com", "www.example.com"]


def test_invalid_json_raises_clear_error(monkeypatch):
    monkeypatch.setenv("TRUSTED_HOSTS", "[not valid json")
    with pytest.raises(ValueError):
        Settings(_env_file=None)


def test_empty_contact_email_falls_back_to_default(monkeypatch):
    # `CONTACT_EMAIL=` in .env must not break /openapi.json generation
    # (FastAPI validates the contact email as a pydantic EmailStr).
    monkeypatch.setenv("CONTACT_EMAIL", "")
    s = Settings(_env_file=None)
    assert s.CONTACT_EMAIL == "team@petinsight.ai"
