"""Dataset endpoint tests."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


class TestDataset:
    def test_dataset_version(self):
        resp = client.get("/dataset/version")
        assert resp.status_code in (200, 503)
        if resp.status_code == 200:
            body = resp.json()
            assert "version_number" in body
            assert "total_breeds" in body
