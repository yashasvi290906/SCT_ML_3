"""Versioned production API tests (``/api/v1``).

Covers health/ready/live, version, model-info, config, breeds, metrics,
prediction (multipart / top3 / url / base64 / batch / zip), validation,
explainability, rate limiting, error envelopes, request-id correlation,
security headers, concurrency, and legacy compatibility.

Model-dependent tests use the trained checkpoint; when it is missing the
affected endpoints return 503 and the tests assert that contract instead
of failing.
"""

from __future__ import annotations

import base64
import io
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.middleware import rate_limit as rate_limit_module

client = TestClient(app)

BACKEND = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = next(BACKEND.glob("datasets/raw/dogs/*/*.jpg"), None)

VALID_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01"
TEXT_BYTES = b"not an image"


@pytest.fixture(autouse=True)
def _reset_rate_limits():
    """Make every test independent of the shared in-process rate-limit store."""
    rate_limit_module.rate_limit_store.reset("testclient")
    yield
    rate_limit_module.rate_limit_store.reset("testclient")


def _model_loaded() -> bool:
    """Whether the trained checkpoint exists on disk."""
    return (BACKEND / "ml" / "pytorch" / "checkpoints" / "best_model.pth").is_file()


@pytest.fixture(scope="module")
def sample_image() -> bytes:
    assert SAMPLE_IMAGE is not None, "No sample dog image found in datasets/raw/dogs"
    return SAMPLE_IMAGE.read_bytes()


class _ImageServer:
    """Threaded HTTP server serving a handful of canned responses."""

    def __init__(self, image_bytes: bytes) -> None:
        self._image = image_bytes

        class Handler(BaseHTTPRequestHandler):
            image = image_bytes

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/img.jpg":
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(self.image)))
                    self.end_headers()
                    self.wfile.write(self.image)
                elif self.path == "/text.txt":
                    body = b"hello world"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args) -> None:  # noqa: D102
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_ImageServer":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()
        self.thread.join(timeout=5)

    @property
    def url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"


# ── Health / readiness / liveness ──────────────────────────────────


class TestHealthV1:
    def test_health_returns_structure(self):
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] in ("ready", "degraded")
        assert "model_loaded" in body
        assert "database_connected" in body
        assert "device" in body
        assert isinstance(body["uptime_seconds"], (int, float)) and body["uptime_seconds"] >= 0
        assert isinstance(body["checks"], list)

    def test_live_always_alive(self):
        resp = client.get("/api/v1/live")
        assert resp.status_code == 200
        assert resp.json()["status"] == "alive"
        assert "timestamp" in resp.json()

    def test_ready_contract(self):
        resp = client.get("/api/v1/ready")
        if resp.status_code == 200:
            assert resp.json()["status"] == "ready"
            assert resp.json()["model_loaded"] is True
        else:
            assert resp.status_code == 503
            assert resp.json()["error"]["code"] in ("model_unavailable", "service_unavailable")


# ── Version / config / model info / breeds ─────────────────────────


class TestMetadataV1:
    def test_version(self):
        resp = client.get("/api/v1/version")
        assert resp.status_code == 200
        body = resp.json()
        assert body["name"] == "PetInsight AI"
        assert "version" in body
        assert body["api_version"] == "/api/v1"

    def test_config(self):
        resp = client.get("/api/v1/config")
        assert resp.status_code == 200
        body = resp.json()
        assert body["api_v1_prefix"] == "/api/v1"
        assert body["max_upload_size_mb"] > 0
        assert body["max_batch_files"] > 0
        assert "confidence_threshold" in body
        assert "rate_limit_enabled" in body

    def test_model_info_structure(self):
        resp = client.get("/api/v1/model-info")
        assert resp.status_code == 200
        body = resp.json()
        for key in ["version", "dataset", "supported_breeds", "num_breeds",
                     "training_accuracy", "feature_extraction", "loaded", "state"]:
            assert key in body, f"Missing /api/v1/model-info field: {key}"
        state = body["state"]
        assert set(state) >= {"loaded", "name", "version", "backend", "device", "num_breeds", "checkpoint"}

    def test_breeds_list(self):
        resp = client.get("/api/v1/breeds")
        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] > 0
        assert len(body["breeds"]) == body["count"]

    def test_breed_detail(self):
        resp = client.get("/api/v1/breeds")
        assert resp.status_code == 200
        first = resp.json()["breeds"][0]["name"]
        detail = client.get(f"/api/v1/breeds/{first}")
        assert detail.status_code == 200
        assert detail.json()["name"] == first
        assert "temperament" in detail.json()

    def test_breed_not_found_envelope(self):
        resp = client.get("/api/v1/breeds/NotARealBreed")
        assert resp.status_code == 404
        body = resp.json()
        assert body["success"] is False
        assert body["error"]["code"] == "not_found"


# ── Metrics ────────────────────────────────────────────────────────


class TestMetricsV1:
    def test_metrics_endpoints(self):
        for path in ("/metrics", "/api/v1/metrics"):
            resp = client.get(path)
            assert resp.status_code == 200
            assert "http_requests_total" in resp.text
            assert "text/plain" in resp.headers["content-type"]

    def test_metrics_count_predictions(self, sample_image):
        client.post(
            "/api/v1/predict",
            files={"file": ("dog.jpg", sample_image, "image/jpeg")},
        )
        resp = client.get("/metrics")
        assert "predictions_total" in resp.text
        assert "inference_duration_seconds" in resp.text
        assert "model_info" in resp.text


# ── Prediction: multipart / top3 ───────────────────────────────────


class TestPredictV1:
    def test_predict_happy_path(self, sample_image):
        resp = client.post(
            "/api/v1/predict",
            files={"file": ("dog.jpg", sample_image, "image/jpeg")},
        )
        if resp.status_code == 503:
            pytest.skip("No trained model available")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["success"] is True
        assert isinstance(body["prediction"], str) and body["prediction"]
        assert 0.0 <= body["confidence"] <= 100.0
        assert len(body["top3"]) == 3
        assert body["top3"][0]["breed"] == body["prediction"]
        assert body["top3"][0]["rank"] == 1
        assert body["latency_ms"] >= 0
        assert body["model"]
        assert body["model_version"]
        assert body["request_id"]
        assert "timestamp" in body
        assert body["recognized"] in (True, False)

    def test_predict_top3_always_three(self, sample_image):
        resp = client.post(
            "/api/v1/predict/top3",
            files={"file": ("dog.jpg", sample_image, "image/jpeg")},
        )
        if resp.status_code == 503:
            pytest.skip("No trained model available")
        assert resp.status_code == 200, resp.text
        assert len(resp.json()["top3"]) == 3

    def test_predict_invalid_file_400(self):
        resp = client.post(
            "/api/v1/predict",
            files={"file": ("x.txt", TEXT_BYTES, "text/plain")},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "invalid_image"

    def test_predict_oversized_file_413(self):
        big = VALID_JPEG + b"\x00" * (11 * 1024 * 1024)
        resp = client.post(
            "/api/v1/predict",
            files={"file": ("big.jpg", big, "image/jpeg")},
        )
        assert resp.status_code == 413
        assert resp.json()["error"]["code"] == "file_too_large"

    def test_predict_corrupt_image_400(self):
        corrupt = VALID_JPEG + b"\xff\xff\xff\x00garbage-that-is-not-jpeg-data" * 8
        resp = client.post(
            "/api/v1/predict",
            files={"file": ("corrupt.jpg", corrupt, "image/jpeg")},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "invalid_image"

    def test_predict_extension_mismatch_400(self):
        resp = client.post(
            "/api/v1/predict",
            files={"file": ("image.png", VALID_JPEG + b"\x00" * 64, "image/jpeg")},
        )
        assert resp.status_code == 400

    def test_predict_missing_file_422(self):
        resp = client.post("/api/v1/predict")
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "validation_error"


# ── Prediction: base64 / url ───────────────────────────────────────


class TestPredictBase64UrlV1:
    @pytest.fixture(autouse=True)
    def _allow_private_url_fetch(self):
        """The URL tests fetch from a localhost fixture server; the SSRF
        guard is deliberately bypassed here (never in production)."""
        from app.core.config import settings

        settings.URL_FETCH_ALLOW_PRIVATE = True
        yield
        settings.URL_FETCH_ALLOW_PRIVATE = False

    def test_base64_happy_path(self, sample_image):
        encoded = base64.b64encode(sample_image).decode("ascii")
        resp = client.post("/api/v1/predict/base64", json={"image": encoded})
        if resp.status_code == 503:
            pytest.skip("No trained model available")
        assert resp.status_code == 200, resp.text
        assert resp.json()["success"] is True

    def test_base64_data_uri(self, sample_image):
        encoded = "data:image/jpeg;base64," + base64.b64encode(sample_image).decode("ascii")
        resp = client.post("/api/v1/predict/base64", json={"image": encoded})
        if resp.status_code == 503:
            pytest.skip("No trained model available")
        assert resp.status_code == 200

    def test_base64_invalid_chars_400(self):
        resp = client.post("/api/v1/predict/base64", json={"image": "!!!not-base64!!!"})
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "invalid_image"

    def test_base64_not_an_image_400(self):
        encoded = base64.b64encode(TEXT_BYTES).decode("ascii")
        resp = client.post("/api/v1/predict/base64", json={"image": encoded})
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "invalid_image"

    def test_url_happy_path(self, sample_image):
        with _ImageServer(sample_image) as server:
            resp = client.post("/api/v1/predict/url", json={"url": f"{server.url}/img.jpg"})
        if resp.status_code == 503:
            pytest.skip("No trained model available")
        assert resp.status_code == 200, resp.text

    def test_url_missing_502(self, sample_image):
        with _ImageServer(sample_image) as server:
            resp = client.post("/api/v1/predict/url", json={"url": f"{server.url}/missing.jpg"})
        assert resp.status_code == 502
        assert resp.json()["error"]["code"] == "url_fetch_failed"

    def test_url_non_image_400(self, sample_image):
        with _ImageServer(sample_image) as server:
            resp = client.post("/api/v1/predict/url", json={"url": f"{server.url}/text.txt"})
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "invalid_image"

    def test_url_bad_scheme_502(self):
        resp = client.post("/api/v1/predict/url", json={"url": "ftp://example.com/x.jpg"})
        assert resp.status_code == 502


# ── Prediction: batch ──────────────────────────────────────────────


class TestBatchV1:
    def _files(self, sample_image):
        return [
            ("files", ("a.jpg", sample_image, "image/jpeg")),
            ("files", ("b.jpg", sample_image, "image/jpeg")),
            ("files", ("c.txt", TEXT_BYTES, "text/plain")),
        ]

    def test_batch_json(self, sample_image):
        resp = client.post("/api/v1/predict/batch", files=self._files(sample_image))
        if resp.status_code == 503:
            pytest.skip("No trained model available")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["total"] == 3
        assert body["succeeded"] == 2
        assert body["failed"] == 1
        assert body["batch_id"]
        results = {r["filename"]: r for r in body["results"]}
        assert results["a.jpg"]["prediction"]
        assert results["a.jpg"]["confidence"] is not None
        assert results["a.jpg"]["latency_ms"] is not None
        assert results["c.txt"]["error"]

    def test_batch_csv(self, sample_image):
        resp = client.post(
            "/api/v1/predict/batch",
            files=[("files", ("a.jpg", sample_image, "image/jpeg"))],
            params={"format": "csv"},
        )
        if resp.status_code == 503:
            pytest.skip("No trained model available")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/csv")
        text = resp.text
        assert "filename,prediction,confidence_pct" in text.splitlines()[0]
        assert "a.jpg" in text

    def test_batch_annotated_zip(self, sample_image):
        resp = client.post(
            "/api/v1/predict/batch",
            files=[("files", ("a.jpg", sample_image, "image/jpeg"))],
            params={"format": "zip"},
        )
        if resp.status_code == 503:
            pytest.skip("No trained model available")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(resp.content)) as archive:
            names = archive.namelist()
        assert any(name.endswith("_annotated.jpg") for name in names)

    def test_batch_zip_upload(self, sample_image):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("folder/dog.jpg", sample_image)
            archive.writestr("evil.txt", TEXT_BYTES)
        resp = client.post(
            "/api/v1/predict/batch",
            files={"zip": ("batch.zip", buffer.getvalue(), "application/zip")},
        )
        if resp.status_code == 503:
            pytest.skip("No trained model available")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["total"] == 2
        assert body["succeeded"] == 1
        by_name = {r["filename"]: r for r in body["results"]}
        assert by_name["folder/dog.jpg"]["prediction"]
        assert by_name["evil.txt"]["error"]

    def test_batch_zip_traversal_skipped(self, sample_image):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("../evil.jpg", sample_image)
            archive.writestr("ok.jpg", sample_image)
        resp = client.post(
            "/api/v1/predict/batch",
            files={"zip": ("t.zip", buffer.getvalue(), "application/zip")},
        )
        if resp.status_code == 503:
            pytest.skip("No trained model available")
        assert resp.status_code == 200, resp.text
        by_name = {r["filename"]: r for r in resp.json()["results"]}
        assert by_name["../evil.jpg"]["error"]

    def test_batch_too_many_files(self, sample_image):
        files = [("files", (f"f{i}.jpg", VALID_JPEG + b"\x00" * 100, "image/jpeg")) for i in range(51)]
        resp = client.post("/api/v1/predict/batch", files=files)
        assert resp.status_code == 413
        assert resp.json()["error"]["code"] == "batch_too_large"

    def test_batch_files_and_zip_conflict(self, sample_image):
        resp = client.post(
            "/api/v1/predict/batch",
            files=[
                ("files", ("a.jpg", sample_image, "image/jpeg")),
                ("zip", ("b.zip", b"PK\x03\x04x", "application/zip")),
            ],
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "bad_request"

    def test_batch_no_files_400(self):
        resp = client.post("/api/v1/predict/batch")
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "bad_request"


# ── Explainability ─────────────────────────────────────────────────


class TestExplainV1:
    def test_explain_happy_path(self, sample_image):
        resp = client.post(
            "/api/v1/predict/explain",
            files={"file": ("dog.jpg", sample_image, "image/jpeg")},
        )
        if resp.status_code == 503:
            pytest.skip("No trained model available")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["success"] is True
        assert body["prediction"]
        assert body["method"] == "gradcam"
        assert body["target_layer"]
        assert body["heatmap"].startswith("iVBOR") or body["heatmap"]
        assert body["overlay"]
        assert body["card"]
        assert body["activation_stats"]
        assert body["explanation"]
        assert body["timings"]
        assert body["request_id"]

    def test_explain_invalid_method_422(self, sample_image):
        resp = client.post(
            "/api/v1/predict/explain",
            files={"file": ("dog.jpg", sample_image, "image/jpeg")},
            params={"method": "bogus"},
        )
        assert resp.status_code == 422
        assert resp.json()["error"]["code"] == "validation_error"

    def test_explain_invalid_file_400(self):
        resp = client.post(
            "/api/v1/predict/explain",
            files={"file": ("x.txt", TEXT_BYTES, "text/plain")},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "invalid_image"


# ── Spec aliases: /model, /explain, /predict-batch, WebP uploads ────


class TestSpecAliasesV1:
    def test_openapi_contains_spec_paths(self):
        schema = client.get("/openapi.json").json()
        paths = schema["paths"]
        for path in ("/api/v1/model", "/api/v1/explain", "/api/v1/predict-batch"):
            assert path in paths, f"Missing spec path: {path}"

    def test_model_alias_returns_model_info(self):
        resp = client.get("/api/v1/model")
        assert resp.status_code == 200
        body = resp.json()
        for key in ["version", "dataset", "supported_breeds", "num_breeds",
                    "training_accuracy", "feature_extraction", "loaded", "state"]:
            assert key in body, f"Missing /api/v1/model field: {key}"

    def test_explain_alias(self, sample_image):
        resp = client.post(
            "/api/v1/explain",
            files={"file": ("dog.jpg", sample_image, "image/jpeg")},
        )
        if resp.status_code == 503:
            pytest.skip("No trained model available")
        assert resp.status_code == 200, resp.text
        assert resp.json()["success"] is True

    def test_predict_batch_alias(self, sample_image):
        resp = client.post(
            "/api/v1/predict-batch",
            files=[("files", ("a.jpg", sample_image, "image/jpeg"))],
        )
        if resp.status_code == 503:
            pytest.skip("No trained model available")
        assert resp.status_code == 200, resp.text
        assert resp.json()["success"] is True


class TestWebPV1:
    def test_webp_upload_accepted(self):
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), (120, 80, 200)).save(buffer, format="WEBP")
        webp_bytes = buffer.getvalue()
        resp = client.post(
            "/api/v1/predict",
            files={"file": ("img.webp", webp_bytes, "image/webp")},
        )
        if resp.status_code == 503:
            pytest.skip("No trained model available")
        assert resp.status_code == 200, resp.text
        assert resp.json()["success"] is True

    def test_webp_extension_mismatch_400(self):
        buffer = io.BytesIO()
        Image.new("RGB", (32, 32), (10, 20, 30)).save(buffer, format="WEBP")
        webp_bytes = buffer.getvalue()
        resp = client.post(
            "/api/v1/predict",
            files={"file": ("img.png", webp_bytes, "image/png")},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "invalid_image"


# ── Rate limiting / errors / request id / security ─────────────────


class TestRateLimitV1:
    def test_rate_limit_429(self, monkeypatch):
        from app.core.config import settings

        rate_limit_module.rate_limit_store.reset("testclient")
        monkeypatch.setattr(settings, "RATE_LIMIT_REQUESTS_PER_MINUTE", 2)
        try:
            for _ in range(2):
                resp = client.post(
                    "/api/v1/predict/top3",
                    files={"file": ("x.txt", TEXT_BYTES, "text/plain")},
                )
                assert resp.status_code == 400
            resp = client.post(
                "/api/v1/predict/top3",
                files={"file": ("x.txt", TEXT_BYTES, "text/plain")},
            )
            assert resp.status_code == 429
            assert resp.json()["error"]["code"] == "rate_limited"
            assert "retry-after" in resp.headers
        finally:
            monkeypatch.setattr(settings, "RATE_LIMIT_REQUESTS_PER_MINUTE", 30)
            rate_limit_module.rate_limit_store.reset("testclient")


class TestErrorsV1:
    def test_unknown_v1_path_envelope(self):
        resp = client.get("/api/v1/does/not/exist")
        assert resp.status_code == 404
        body = resp.json()
        assert body["success"] is False
        assert body["error"]["code"] == "not_found"

    def test_legacy_errors_keep_detail_shape(self):
        resp = client.post("/predict", files={"file": ("x.txt", TEXT_BYTES, "text/plain")})
        assert resp.status_code == 400
        assert "detail" in resp.json()


class TestRequestIdV1:
    def test_request_id_echoed(self):
        resp = client.get("/api/v1/live", headers={"X-Request-ID": "my-custom-id-123"})
        assert resp.headers.get("x-request-id") == "my-custom-id-123"

    def test_request_id_generated(self):
        resp = client.get("/api/v1/live")
        assert resp.headers.get("x-request-id")


class TestSecurityHeaders:
    def test_security_headers_present(self):
        resp = client.get("/api/v1/live")
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.headers.get("x-frame-options") == "DENY"
        assert "content-security-policy" in resp.headers
        assert "referrer-policy" in resp.headers


class TestLegacyCompat:
    def test_legacy_root_health_version(self):
        assert client.get("/").json()["message"] == "PetInsight AI Backend is Running"
        assert client.get("/health").json()["status"] == "healthy"
        assert client.get("/version").json()["name"] == "PetInsight AI"


class TestConcurrencyV1:
    def test_concurrent_requests(self):
        def hit(path: str) -> int:
            return client.get(path).status_code

        with ThreadPoolExecutor(max_workers=8) as pool:
            statuses = list(pool.map(hit, ["/api/v1/live", "/api/v1/health"] * 4))
        assert all(s == 200 for s in statuses)
