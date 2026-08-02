"""Security hardening tests — SSRF guard, ZIP-bomb defense, rate limits.

These tests exercise the defensive layers added during the production
hardening phase:

* ``_validate_url_host`` / ``_is_private_ip`` (SSRF)
* ``predict_batch_zip`` member caps (zip bombs, zip-slip, traversal)
* ``_read_limited`` streaming decompression cap (forged headers)
* ``_client_key`` X-Forwarded-For validation
* rate-limit enforcement on legacy routes
"""

from __future__ import annotations

import io
import zipfile
from types import SimpleNamespace

import ipaddress
import pytest
from fastapi import Request

from app.core.dependencies import _client_key, predict_rate_limit
from app.core.exceptions import FileTooLargeError, RateLimitError, UrlFetchError
from app.middleware import rate_limit as rate_limit_module
from app.services.api.prediction import (
    MAX_ZIP_RATIO,
    PredictionApiService,
    _is_private_ip,
    _read_limited,
    _safe_member_name,
    _validate_url_host,
)

PRIVATE_IPS = [
    "10.0.0.1", "10.255.255.255",          # RFC 1918
    "172.16.0.1", "172.31.255.255",
    "192.168.0.1", "192.168.255.255",
    "127.0.0.1", "127.0.0.2",              # loopback
    "169.254.169.254", "169.254.0.1",      # link-local / cloud metadata
    "0.0.0.0", "100.64.0.1",               # unspecified / CGNAT
    "198.18.0.1", "192.0.0.1", "240.0.0.1", "255.255.255.255",
    "::1", "::", "fe80::1", "fc00::1", "ff00::",
]

PUBLIC_IPS = ["8.8.8.8", "1.1.1.1", "93.184.216.34", "2606:4700:4700::1111"]


@pytest.fixture(autouse=True)
def _reset_rate_limits():
    rate_limit_module.rate_limit_store.reset("testclient")
    yield
    rate_limit_module.rate_limit_store.reset("testclient")


class _StubPredictor:
    """Minimal predictor so batch flow runs without loading the real model."""

    class _Loader:
        loaded = True

    loader = _Loader()
    model_name = "stub"
    version = "0.0.0"
    backend = "pytorch"
    device = "cpu"
    class_names = ["stub"]

    def ensure_loaded(self) -> None:
        pass


@pytest.fixture
def service() -> PredictionApiService:
    return PredictionApiService(predictor=_StubPredictor())


def _spy_validation(service: PredictionApiService) -> list[tuple[str, int]]:
    """Wrap ``_validate_single`` to record what each member actually reached
    batch validation with (proves zip-bomb members arrive empty)."""
    seen: list[tuple[str, int]] = []
    original = service._validate_single

    def spy(data: bytes, filename: str) -> tuple[bool, str]:
        seen.append((filename, len(data)))
        return original(data, filename)

    service._validate_single = spy  # type: ignore[method-assign]
    return seen


# ── SSRF helpers ─────────────────────────────────────────────────────


def test_private_ip_detection():
    for ip in PRIVATE_IPS:
        assert _is_private_ip(ipaddress.ip_address(ip)), f"{ip} should be private"


def test_public_ip_detection():
    for ip in PUBLIC_IPS:
        assert not _is_private_ip(ipaddress.ip_address(ip)), f"{ip} should be public"


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/x.jpg",
        "http://127.0.0.1/x.jpg",
        "http://10.0.0.1/x.jpg",
        "http://192.168.1.1/x.jpg",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]/x.jpg",
    ],
)
def test_validate_url_host_rejects_private(url: str):
    with pytest.raises(UrlFetchError):
        _validate_url_host(url)


def test_validate_url_host_requires_host():
    with pytest.raises(UrlFetchError):
        _validate_url_host("http:///nohost.jpg")
    with pytest.raises(UrlFetchError):
        _validate_url_host("not a url")


def test_predict_url_rejects_private_before_connecting(service: PredictionApiService):
    """Validation must raise before any network I/O happens."""
    with pytest.raises(UrlFetchError):
        service.predict_url("http://localhost:9/x.jpg")
    with pytest.raises(UrlFetchError):
        service.predict_url("http://169.254.169.254/latest/meta-data")


def test_predict_url_requires_http_scheme(service: PredictionApiService):
    with pytest.raises(UrlFetchError):
        service.predict_url("file:///etc/passwd")


def test_predict_url_redirect_hook_validates_each_hop(monkeypatch):
    """httpx passes a Request (not a str) to redirect hooks; the hook must
    unwrap the URL and still enforce the private-IP guard."""
    captured: dict = {}

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)
            raise UrlFetchError(message="captured client construction")

    monkeypatch.setattr("httpx.Client", _FakeClient)

    service = PredictionApiService(predictor=_StubPredictor())
    with pytest.raises(UrlFetchError):
        service.predict_url("http://8.8.8.8/start.jpg")

    hooks = captured["event_hooks"]["redirect"]
    assert hooks, "redirect hook must be registered"
    hook = hooks[0]
    with pytest.raises(UrlFetchError):
        hook(SimpleNamespace(url="http://localhost/internal.jpg"))


# ── ZIP bomb / zip-slip ──────────────────────────────────────────────


def _zip_bytes(names: list[str], payloads: list[bytes] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for i, name in enumerate(names):
            payload = payloads[i] if payloads else b"tiny"
            archive.writestr(name, payload)
    return buf.getvalue()


def test_batch_zip_not_a_zip(service: PredictionApiService):
    with pytest.raises(Exception) as exc:
        service.predict_batch_zip(b"this is not a zip archive at all", filename="bad.zip")
    assert exc.type.__name__ in ("ImageValidationError",)


def test_batch_zip_empty_archive(service: PredictionApiService):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w"):
        pass
    with pytest.raises(Exception) as exc:
        service.predict_batch_zip(buf.getvalue())
    assert exc.type.__name__ in ("ImageValidationError", "BadRequestError")


def test_batch_zip_too_many_members(service: PredictionApiService):
    names = [f"img_{i}.jpg" for i in range(51)]  # MAX_BATCH_FILES = 50
    with pytest.raises(Exception) as exc:
        service.predict_batch_zip(_zip_bytes(names))
    assert exc.type.__name__ in ("BatchTooLargeError",)


def test_batch_zip_ratio_bomb(service: PredictionApiService):
    """Highly compressible member (ratio > 200) must be emptied, never
    decompressed into memory."""
    payload = b"\x00" * (30 * 1024 * 1024)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("bomb.jpg", payload)
    zip_data = buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(zip_data)) as check:
        info = check.infolist()[0]
        ratio = info.file_size / max(1, info.compress_size)
    assert ratio > MAX_ZIP_RATIO, "test fixture must be a genuine ratio bomb"

    seen = _spy_validation(service)
    outcome = service.predict_batch_zip(zip_data)
    assert seen == [("bomb.jpg", 0)], "bomb member must reach validation empty"
    member = outcome.items[0]
    assert member.error is not None  # empty payload fails image validation


def test_batch_zip_zip_slip_traversal(service: PredictionApiService):
    seen = _spy_validation(service)
    outcome = service.predict_batch_zip(_zip_bytes(["../../etc/passwd"]))
    assert seen == [("../../etc/passwd", 0)], "traversal member must be dropped empty"
    assert outcome.items[0].error is not None


def test_batch_zip_absolute_path_member(service: PredictionApiService):
    seen = _spy_validation(service)
    service.predict_batch_zip(_zip_bytes(["/etc/passwd"]))
    assert seen == [("/etc/passwd", 0)]


def test_safe_member_name():
    assert not _safe_member_name("../x.jpg")
    assert not _safe_member_name("..\\evil.jpg")
    assert not _safe_member_name("/etc/passwd")
    assert not _safe_member_name("a/../../b.jpg")
    assert _safe_member_name("normal.jpg")
    assert _safe_member_name("a/b/c.jpg")
    assert _safe_member_name("..hidden.jpg")


def test_read_limited_caps_streamed_bytes():
    """Even with forged headers, decompression is capped while streaming."""
    with pytest.raises(FileTooLargeError):
        _read_limited(io.BytesIO(b"x" * 1000), max_bytes=100)


def test_batch_zip_valid_members_pass_through(service: PredictionApiService):
    """A well-formed member keeps its bytes (empty result only when the
    payload itself is not a valid image)."""
    seen = _spy_validation(service)
    outcome = service.predict_batch_zip(_zip_bytes(["dog.jpg"]))
    assert seen == [("dog.jpg", 4)]
    assert outcome.items[0].error is not None  # b"tiny" is not a valid image


# ── X-Forwarded-For validation ───────────────────────────────────────


def _request(client: tuple | None, xff: str | None = None) -> Request:
    headers = [(b"x-forwarded-for", xff.encode())] if xff else []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "headers": headers,
        "client": client,
        "server": ("test", 80),
    }
    return Request(scope)


def test_client_key_trusts_peer_when_not_proxy():
    assert _client_key(_request(client=("10.1.2.3", 1), xff="1.2.3.4")) == "10.1.2.3"


def test_client_key_trusts_valid_xff_from_localhost_proxy():
    assert _client_key(_request(client=("127.0.0.1", 1), xff="8.8.8.8")) == "8.8.8.8"


def test_client_key_ignores_invalid_xff():
    assert _client_key(_request(client=("127.0.0.1", 1), xff="garbage")) == "127.0.0.1"


def test_client_key_parses_first_valid_xff_entry():
    assert _client_key(_request(client=None, xff="8.8.8.8, 9.9.9.9")) == "8.8.8.8"


def test_client_key_falls_back_to_unknown():
    assert _client_key(_request(client=None)) == "unknown"


# ── Rate limits on legacy routes ─────────────────────────────────────


def test_legacy_predict_rate_limit_enforced():
    req = _request(client=("1.2.3.4", 1))
    for _ in range(30):
        predict_rate_limit(req)
    with pytest.raises(RateLimitError):
        predict_rate_limit(req)
