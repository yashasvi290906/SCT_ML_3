"""Health endpoint tests."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


class TestHealth:
    def test_root(self):
        resp = client.get("/")
        assert resp.status_code == 200
        body = resp.json()
        assert body["message"] == "PetInsight AI Backend is Running"

    def test_health(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "healthy"

    def test_version(self):
        resp = client.get("/version")
        assert resp.status_code == 200
        body = resp.json()
        assert body["name"] == "PetInsight AI"
        assert "version" in body

    def test_startup_validation(self):
        resp = client.get("/startup-validation")
        assert resp.status_code == 200
        body = resp.json()
        assert "status" in body
        assert "checks" in body
