"""Contribution endpoint tests.

NOTE: These tests require MONGODB_URI to be set. Without it,
most contribution tests will return 200 with success=False.
"""

from io import BytesIO

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _jpeg_bytes() -> bytes:
    """Create a minimal valid JPEG in-memory."""
    buf = BytesIO()
    # Minimal JPEG SOI + EOI
    buf.write(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\xff\xc4\x00\xb5\x10\x00\x02\x01\x03\x03\x02\x04\x03\x05\x05\x04\x04\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x11\x04\x12!1\x05\x06\x13\x14a\"Qq\x07\x81\x91\xa1\xb1\xc1\x08#R\xd1\x15\x92\xd2\xe1\xf0$2\x82\x16\x17\x18%3\xa3\xb3\xc3\xd3\xe3\x84\xc4\xd4\xe4\xf4\xa4\xb4\xc4\xd4\xe4\xf4\xff\xda\x00\x08\x01\x01\x00\x00?\x00\x9b\xa2\xe5\xab\xf8U\xd2\x7f\xff\xd9")
    return buf.getvalue()


class TestContribution:
    def test_contribution_no_images(self):
        resp = client.post("/contribute", data={
            "contribution_type": "existing_breed",
            "breed_name": "Test Breed",
            "species": "cat",
        })
        assert resp.status_code == 400

    def test_contribution_invalid_type(self):
        img = _jpeg_bytes()
        resp = client.post("/contribute", data={
            "contribution_type": "invalid_type",
            "breed_name": "Test",
            "species": "cat",
        }, files={"images": ("test.jpg", img, "image/jpeg")})
        assert resp.status_code == 400

    def test_contribution_invalid_species(self):
        img = _jpeg_bytes()
        resp = client.post("/contribute", data={
            "contribution_type": "existing_breed",
            "breed_name": "Test",
            "species": "bird",
        }, files={"images": ("test.jpg", img, "image/jpeg")})
        assert resp.status_code == 400

    def test_contribution_no_breed_name(self):
        img = _jpeg_bytes()
        resp = client.post("/contribute", data={
            "contribution_type": "existing_breed",
            "breed_name": "",
            "species": "cat",
        }, files={"images": ("test.jpg", img, "image/jpeg")})
        # FastAPI Form validation may return 422 instead of handler's 400
        assert resp.status_code in (400, 422)
