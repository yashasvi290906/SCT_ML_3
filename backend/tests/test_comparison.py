"""Comparison endpoint tests."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


class TestComparison:
    def test_compare_two_breeds(self):
        resp = client.post("/compare", json={"breeds": ["Persian Cat", "Siamese Cat"]})
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["breeds"]) == 2
        assert body["breeds"][0]["breed"] == "Persian Cat"
        assert body["breeds"][1]["breed"] == "Siamese Cat"
        assert isinstance(body["shared_traits"], list)

    def test_compare_three_breeds(self):
        resp = client.post("/compare", json={
            "breeds": ["Persian Cat", "Siamese Cat", "Bengal Cat"],
        })
        assert resp.status_code == 200
        assert len(resp.json()["breeds"]) == 3

    def test_compare_not_found(self):
        resp = client.post("/compare", json={"breeds": ["Nonexistent", "FakeBreed"]})
        assert resp.status_code == 404

    def test_compare_shared_traits(self):
        resp = client.post("/compare", json={
            "breeds": ["Persian Cat", "Siamese Cat"],
        })
        body = resp.json()
        for item in body["breeds"]:
            assert "details" in item
            assert "name" in item["details"]
            assert "origin" in item["details"]
