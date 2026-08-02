"""Dataset version tracking service.

Maintains version history for every dataset update (approved contribution).
Version numbers follow semantic versioning:

- **Major** bump (``2.0.0``): a new breed is added to the dataset.
- **Minor** bump (``1.1.0``): new images are added for existing breeds.
- **Patch** bump (``1.0.1``): corrections or metadata-only changes.

Usage::

    from app.services.dataset_version import DatasetVersionService

    svc = DatasetVersionService(db)
    v = await svc.record_approval(breed="Persian Cat", image_count=3)
    info = await svc.get_current_version()
"""

from __future__ import annotations

from typing import Any

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.config.dataset import dataset_config
from app.database.repositories.datasets import DatasetVersionRepository


class DatasetVersionService:
    """Manages dataset version lifecycle."""

    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._repo = DatasetVersionRepository(db)

    async def record_approval(
        self,
        breed: str,
        image_count: int,
        is_new_breed: bool = False,
        notes: str = "",
    ) -> dict[str, Any]:
        """Record a new dataset version after an approved contribution.

        Returns the new version document.
        """
        latest = await self._repo.get_latest_version()

        if latest is None:
            # First version — seed from the original dataset
            new_version = "1.0.0"
            total_images = dataset_config.NUM_IMAGES
            total_breeds = dataset_config.NUM_BREEDS
            added_breeds: list[str] = []
        else:
            total_images = latest.get("total_images", dataset_config.NUM_IMAGES)
            total_breeds = latest.get("total_breeds", dataset_config.NUM_BREEDS)
            prev_version = latest.get("version", "1.0.0")
            new_version = self._bump_version(prev_version, is_new_breed)

        total_images += image_count
        added_breeds = [breed] if is_new_breed else []

        if is_new_breed:
            total_breeds += 1

        await self._repo.add_version(
            version=new_version,
            source=dataset_config.SOURCE_NAME,
            added_images=image_count,
            added_breeds=added_breeds,
            total_images=total_images,
            total_breeds=total_breeds,
            notes=notes,
        )

        return await self._repo.get_latest_version()  # type: ignore[return-value]

    async def get_current_version(self) -> dict[str, Any] | None:
        """Return the latest dataset version document, or ``None``."""
        return await self._repo.get_latest_version()

    async def get_version_history(
        self,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return version history, newest first."""
        return await self._repo.list_versions(limit=limit)

    @staticmethod
    def _bump_version(current: str, is_new_breed: bool) -> str:
        """Increment semantic version.

        - New breed → major bump (``1.2.3`` → ``2.0.0``).
        - New images → minor bump (``1.2.3`` → ``1.3.0``).
        """
        parts = current.split(".")
        major, minor = int(parts[0]), int(parts[1])
        if is_new_breed:
            return f"{major + 1}.0.0"
        return f"{major}.{minor + 1}.0"
