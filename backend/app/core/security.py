from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Image validation ───────────────────────────────────────────────

ALLOWED_MIME_TYPES: dict[str, set[str]] = {
    "image/jpeg": {".jpg", ".jpeg"},
    "image/png": {".png"},
    "image/webp": {".webp"},
}

MAGIC_BYTES: dict[str, bytes] = {
    "image/jpeg": b"\xff\xd8\xff",
    "image/png": b"\x89PNG\r\n\x1a\n",
}

WEBP_MAGIC = (b"RIFF", b"WEBP")  # at offsets 0 and 8 respectively

MAX_HEADER_BYTES = 32


def detect_mime_from_bytes(data: bytes) -> str | None:
    """Detect MIME type from magic bytes (header sniffing).

    Returns ``"image/jpeg"``, ``"image/png"``, ``"image/webp"``, or
    ``None``.  WebP files are RIFF containers, so the ``"WEBP"`` marker
    sits at offset 8 rather than at the start of the file.
    """
    for mime, magic in MAGIC_BYTES.items():
        if data[: len(magic)] == magic:
            return mime
    if len(data) >= 12 and data[:4] == WEBP_MAGIC[0] and data[8:12] == WEBP_MAGIC[1]:
        return "image/webp"
    return None


def validate_image_bytes(data: bytes, filename: str | None = None) -> tuple[bool, str]:
    """Validate image content via magic bytes and optional extension check.

    Returns ``(is_valid, error_message)``.
    """
    if not data:
        return False, "Empty file"

    mime = detect_mime_from_bytes(data)
    if mime is None:
        return False, "File content does not match a supported image format (JPEG/PNG/WebP)"

    if filename:
        ext = Path(filename).suffix.lower()
        # Extension is a cross-check only: blob uploads often have no
        # extension, and magic-byte sniffing above is authoritative.
        if ext:
            allowed_exts = ALLOWED_MIME_TYPES.get(mime, set())
            if ext not in allowed_exts:
                return (
                    False,
                    f"File extension '{ext}' does not match content type '{mime}'",
                )

    return True, ""


# ── Secure filename handling ───────────────────────────────────────


def secure_filename(original: str | None, prefix: str = "upload") -> str:
    """Generate a safe, UUID-based filename.

    The original extension is preserved (if safe).  All unsafe characters
    are stripped from the extension.  If no safe extension is found,
    ``.jpg`` is used as a fallback.

    Examples::

        >>> secure_filename("cat photo.jpg")
        'upload_a1b2c3d4e5f6.jpg'

        >>> secure_filename("../malicious.exe")
        'upload_a1b2c3d4e5f6.jpg'
    """
    safe_ext = _safe_extension(original)
    return f"{prefix}_{uuid.uuid4().hex[:12]}{safe_ext}"


SAFE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _safe_extension(filename: str | None) -> str:
    if not filename or "." not in filename:
        return ".jpg"
    ext = "." + re.sub(r"[^a-z0-9]", "", filename.rsplit(".", 1)[-1].lower())
    if ext in SAFE_EXTENSIONS:
        return ext
    return ".jpg"


# ── Input sanitization ─────────────────────────────────────────────

HTML_TAG_RE = re.compile(r"<[^>]*>")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_string(value: str | None, max_length: int = 0) -> str:
    """Sanitize a user-provided string.

    * Strips HTML tags
    * Removes control characters
    * Trims leading/trailing whitespace
    * Collapses internal whitespace runs
    * Optionally truncates to *max_length* (0 = no truncation)
    """
    if not value:
        return ""
    s = HTML_TAG_RE.sub("", value)
    s = CONTROL_CHARS_RE.sub("", s)
    s = " ".join(s.split())
    if max_length > 0 and len(s) > max_length:
        s = s[:max_length].rstrip()
    return s


def sanitize_filename_component(value: str | None, max_length: int = 100) -> str:
    """Sanitize a string that will appear in a filename or path.

    Keeps only alphanumeric, spaces, hyphens, underscores, and dots.
    """
    if not value:
        return "unnamed"
    s = sanitize_string(value, max_length)
    s = re.sub(r"[^\w\s\-.]", "", s)
    s = s.strip(" .")
    return s or "unnamed"


# ── Upload size enforcement ────────────────────────────────────────

MAX_UPLOAD_MB = 10
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_FILES_PER_REQUEST = 5


def validate_upload_size(data: bytes) -> tuple[bool, str]:
    """Check that *data* does not exceed the maximum upload size."""
    if len(data) > MAX_UPLOAD_BYTES:
        size_mb = len(data) / (1024 * 1024)
        return (
            False,
            f"File too large ({size_mb:.1f} MB). Maximum allowed: {MAX_UPLOAD_MB} MB",
        )
    return True, ""
