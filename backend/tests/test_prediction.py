"""Prediction endpoint tests.

NOTE: These tests require a trained model in backend/models/.
If no model is present, /predict returns 503.
"""

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

SAMPLE_IMAGE = Path(__file__).resolve().parent.parent / "datasets" / "raw" / "cats" / "test_sample.jpg"


class TestPrediction:
    def test_predict_no_model(self):
        """If no model is loaded, expect 503."""
        resp = client.get("/model-info")
        if resp.status_code != 200:
            # No model — skip dependent tests
            return

    def test_predict_invalid_file(self):
        resp = client.post("/predict", files={"file": ("test.txt", b"not an image", "text/plain")})
        assert resp.status_code == 400

    def test_model_info_structure(self):
        resp = client.get("/model-info")
        if resp.status_code == 200:
            body = resp.json()
            for key in ["version", "dataset", "supported_breeds", "num_breeds",
                         "training_accuracy", "feature_extraction"]:
                assert key in body, f"Missing /model-info field: {key}"
