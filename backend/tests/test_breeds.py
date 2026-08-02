"""Breed endpoint tests."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


class TestBreeds:
    def test_list_breeds(self):
        resp = client.get("/breeds")
        assert resp.status_code == 200
        body = resp.json()
        assert "count" in body
        assert "breeds" in body
        assert body["count"] >= 37
        for b in body["breeds"]:
            assert "name" in b
            assert "species" in b
            assert "origin" in b

    def test_get_breed_exact(self):
        resp = client.get("/breed/Persian%20Cat")
        assert resp.status_code == 200
        body = resp.json()
        assert body["name"] == "Persian Cat"
        assert body["species"] == "cat"
        assert body["origin"] == "Iran"

    def test_get_breed_fuzzy_prefix(self):
        resp = client.get("/breed/Persian")
        assert resp.status_code == 200
        assert resp.json()["name"] == "Persian Cat"

    def test_get_breed_case_insensitive(self):
        resp = client.get("/breed/persian%20cat")
        assert resp.status_code == 200
        assert resp.json()["name"] == "Persian Cat"

    def test_get_breed_not_found(self):
        resp = client.get("/breed/NonexistentBreed")
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"].lower()

    def test_get_breed_dog(self):
        resp = client.get("/breed/Golden%20Retriever")
        assert resp.status_code == 200
        body = resp.json()
        assert body["name"] == "Golden Retriever"
        assert body["species"] == "dog"
        assert body["apartment_friendly"] is False

    def test_search_breeds(self):
        resp = client.post("/breeds/search", params={"query": "cat", "limit": 5})
        assert resp.status_code == 200
        results = resp.json()
        assert isinstance(results, list)
        assert len(results) <= 5
        for b in results:
            assert "name" in b

    def test_search_breeds_all_fields(self):
        resp = client.get("/breed/Maine%20Coon%20Cat")
        assert resp.status_code == 200
        b = resp.json()
        for field in ["name", "species", "origin", "country", "lifespan", "weight",
                       "height", "coat_type", "temperament", "energy_level",
                       "trainability", "exercise_needs", "grooming_needs",
                       "health_issues", "diet", "climate_suitability",
                       "apartment_friendly", "good_with_children",
                       "good_with_other_pets", "interesting_facts", "similar_breeds"]:
            assert field in b, f"Missing field: {field}"
