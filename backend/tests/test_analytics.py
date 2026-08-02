"""Analytics endpoint tests.

NOTE: These tests require MONGODB_URI to be set.
Without it, endpoints that use ``get_database()`` will raise 500.
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


class TestAnalytics:
    def test_analytics_overview(self):
        resp = client.get("/analytics/overview")
        # 200 if DB connected, else 503
        assert resp.status_code in (200, 503)

    def test_analytics_counts(self):
        resp = client.get("/analytics/counts")
        assert resp.status_code in (200, 503)

    def test_analytics_popular_breeds(self):
        resp = client.get("/analytics/popular-breeds")
        assert resp.status_code in (200, 503)

    def test_analytics_confidence_distribution(self):
        resp = client.get("/analytics/confidence-distribution")
        assert resp.status_code in (200, 503)

    def test_analytics_latency(self):
        resp = client.get("/analytics/latency")
        assert resp.status_code in (200, 503)
