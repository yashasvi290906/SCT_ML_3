"""Security validation tests."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.security import validate_image_bytes, validate_upload_size, sanitize_string, secure_filename

client = TestClient(app)

VALID_WEBP = b"RIFF\x00\x00\x00\x00WEBPVP8 "


class TestImageValidation:
    def test_valid_jpeg_magic_bytes(self):
        ok, _ = validate_image_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF", "test.jpg")
        assert ok is True

    def test_valid_jpeg_without_extension(self):
        ok, err = validate_image_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF", "blob")
        assert ok is True
        assert err == ""

    def test_valid_png_without_filename(self):
        ok, _ = validate_image_bytes(b"\x89PNG\r\n\x1a\n", None)
        assert ok is True

    def test_valid_png_magic_bytes(self):
        ok, _ = validate_image_bytes(b"\x89PNG\r\n\x1a\n", "test.png")
        assert ok is True

    def test_valid_webp_magic_bytes(self):
        ok, _ = validate_image_bytes(VALID_WEBP, "test.webp")
        assert ok is True

    def test_webp_extension_mismatch(self):
        ok, err = validate_image_bytes(VALID_WEBP, "test.png")
        assert ok is False
        assert err is not None

    def test_bmp_rejected(self):
        ok, err = validate_image_bytes(b"BM\x00\x00\x00\x00", "test.bmp")
        assert ok is False
        assert err is not None

    def test_gif_rejected(self):
        ok, err = validate_image_bytes(b"GIF89a\x00\x00\x00\x00", "test.gif")
        assert ok is False
        assert err is not None

    def test_tiff_rejected(self):
        ok, err = validate_image_bytes(b"II*\x00", "test.tiff")
        assert ok is False
        assert err is not None

    def test_invalid_magic_bytes(self):
        ok, err = validate_image_bytes(b"<html>notanimage</html>", "test.jpg")
        assert ok is False
        assert err is not None

    def test_mime_mismatch(self):
        ok, err = validate_image_bytes(b"\xff\xd8\xff\xe0", "test.png")
        assert ok is False
        assert err is not None

    def test_upload_size_within_limit(self):
        ok, _ = validate_upload_size(b"a" * 1024 * 1024)
        assert ok is True

    def test_upload_size_exceeds_limit(self):
        ok, err = validate_upload_size(b"a" * (11 * 1024 * 1024))
        assert ok is False
        assert err is not None


class TestInputSanitization:
    def test_sanitize_strips_html(self):
        result = sanitize_string("<script>alert('xss')</script>Hello")
        assert "<script>" not in result
        assert "Hello" in result

    def test_sanitize_truncates(self):
        result = sanitize_string("a" * 200, max_length=50)
        assert len(result) <= 50

    def test_sanitize_handles_none(self):
        result = sanitize_string(None)
        assert result == ""


class TestSecureFilename:
    def test_secure_filename_has_prefix(self):
        name = secure_filename("test.jpg", "contrib")
        assert name.endswith(".jpg")
        assert "contrib" in name

    def test_secure_filename_removes_paths(self):
        name = secure_filename("../../etc/passwd.jpg", "img")
        assert "/" not in name
        assert ".." not in name

    def test_secure_filename_keeps_webp(self):
        name = secure_filename("photo.webp")
        assert name.endswith(".webp")

    def test_secure_filename_keeps_png(self):
        name = secure_filename("photo.png")
        assert name.endswith(".png")
