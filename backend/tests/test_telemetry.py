"""Tests for the optional OpenTelemetry hooks (no-op by default)."""

from __future__ import annotations

from app import telemetry
from app.core.config import settings


def test_disabled_by_default():
    assert settings.OTEL_ENABLED is False


def test_setup_disabled_returns_false(monkeypatch):
    monkeypatch.setattr(settings, "OTEL_ENABLED", False)
    assert telemetry.setup_otel() is False
    assert telemetry._enabled is False


def test_setup_enabled_without_sdk_degrades_gracefully(monkeypatch):
    monkeypatch.setattr(settings, "OTEL_ENABLED", True)
    monkeypatch.setattr(telemetry, "_enabled", False)

    real_import = __import__

    def _block_otel(name, *args, **kwargs):
        if name == "opentelemetry" or name.startswith("opentelemetry."):
            raise ImportError("no opentelemetry SDK installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _block_otel)
    assert telemetry.setup_otel() is False
    assert telemetry._enabled is False


def test_trace_span_noop_when_disabled():
    telemetry._enabled = False
    telemetry._tracer = None
    result = []

    with telemetry.trace_span("test span", attributes={"k": "v"}):
        result.append("inside")

    assert result == ["inside"]
