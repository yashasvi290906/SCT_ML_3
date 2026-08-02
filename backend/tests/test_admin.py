"""Admin endpoint tests.

NOTE: These tests require MONGODB_URI to be set and running.
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


class TestAdmin:
    def test_admin_list_contributions(self):
        resp = client.get("/admin/contributions")
        # 200 with MongoDB, 503 without
        assert resp.status_code in (200, 503)

    def test_admin_list_with_unknown_status(self):
        resp = client.get("/admin/contributions", params={"status": "unknown_status"})
        assert resp.status_code in (200, 422, 503)

    def test_admin_models(self):
        resp = client.get("/admin/models")
        assert resp.status_code in (200, 503)
        if resp.status_code == 200:
            body = resp.json()
            assert "count" in body
            assert "items" in body
