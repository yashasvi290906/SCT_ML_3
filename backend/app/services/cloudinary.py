"""Cloudinary image upload service for PetInsight AI.

Provides a thin wrapper around the Cloudinary SDK with automatic
graceful degradation when credentials are not configured.

Usage::

    from app.services.cloudinary import cloudinary, CloudinaryError

    try:
        url = await cloudinary.upload(image_bytes, "contrib/my-pet.jpg")
    except CloudinaryError:
        ...
"""

from __future__ import annotations

import io
import logging
from typing import Any

from starlette.concurrency import run_in_threadpool

from app.core.config import settings

logger = logging.getLogger(__name__)


class CloudinaryError(Exception):
    """Raised when a Cloudinary upload fails."""


class CloudinaryService:
    """Upload images to Cloudinary.

    All methods are no-ops that return ``None`` when Cloudinary
    credentials are not configured, so the application continues
    to work without Cloudinary (images are stored as local paths
    instead).
    """

    def __init__(self) -> None:
        self._available: bool | None = None
        self._uploader: Any = None

    @property
    def is_configured(self) -> bool:
        """``True`` if all three Cloudinary env vars are set."""
        return bool(
            settings.CLOUDINARY_CLOUD_NAME
            and settings.CLOUDINARY_API_KEY
            and settings.CLOUDINARY_API_SECRET
        )

    def _ensure_import(self) -> bool:
        """Lazy-import ``cloudinary`` SDK on first use."""
        if self._available is not None:
            return self._available

        if not self.is_configured:
            self._available = False
            return False

        try:
            import cloudinary as _cloud
            import cloudinary.uploader as _uploader

            _cloud.config(
                cloud_name=settings.CLOUDINARY_CLOUD_NAME,
                api_key=settings.CLOUDINARY_API_KEY,
                api_secret=settings.CLOUDINARY_API_SECRET,
                secure=True,
            )
            self._uploader = _uploader
            self._available = True
            logger.info("Cloudinary SDK initialised for cloud %s", settings.CLOUDINARY_CLOUD_NAME)
        except ImportError:
            logger.warning("cloudinary package not installed — uploads will fall back to local paths")
            self._available = False
        except Exception as exc:
            logger.warning("Cloudinary initialisation failed: %s", exc)
            self._available = False

        return self._available

    async def upload(
        self,
        image_bytes: bytes,
        public_id: str,
        folder: str = "contributions",
        **overrides: Any,
    ) -> str | None:
        """Upload *image_bytes* to Cloudinary and return the secure URL.

        Parameters
        ----------
        image_bytes : bytes
            Raw image file content.
        public_id : str
            Unique identifier for the image (without extension).
        folder : str
            Cloudinary folder to place the image in.

        Returns
        -------
        str or None
            Secure HTTPS URL to the uploaded image, or ``None`` if
            Cloudinary is not configured / the upload failed.
        """
        if not self._ensure_import():
            return None

        return await run_in_threadpool(
            self._upload_sync, image_bytes, public_id, folder, overrides
        )

    def _upload_sync(
        self,
        image_bytes: bytes,
        public_id: str,
        folder: str,
        overrides: dict[str, Any],
    ) -> str | None:
        """Synchronous upload (runs in a worker thread — never the loop)."""
        try:
            result = self._uploader.upload(
                io.BytesIO(image_bytes),
                public_id=public_id,
                folder=folder,
                overwrite=False,
                resource_type="image",
                **overrides,
            )
            url: str | None = result.get("secure_url")
            if url:
                logger.debug("Uploaded to Cloudinary: %s", url)
            return url
        except Exception as exc:
            raise CloudinaryError(f"Cloudinary upload failed: {exc}") from exc

    async def delete(self, public_id: str, folder: str = "contributions") -> bool:
        """Delete an image from Cloudinary by its public ID.

        Returns ``True`` on success, ``False`` if Cloudinary is not
        configured.
        """
        if not self._ensure_import():
            return False

        try:
            await run_in_threadpool(self._uploader.destroy, f"{folder}/{public_id}")
            return True
        except Exception:
            logger.exception("Failed to delete %s/%s from Cloudinary", folder, public_id)
            return False


# ── Singleton ─────────────────────────────────────────────────────

cloudinary_service = CloudinaryService()
