"""Repository for the ``dataset_versions`` collection.

Provides provenance tracking for every dataset update —
ensuring reproducibility across experiments.

Usage::

    repo = DatasetVersionRepository(db)
    latest = await repo.get_latest_version()
    vid = await repo.add_version(version="1.0.0", source="Oxford-IIIT Pet Dataset", ...)
"""

from __future__ import annotations

from typing import Any

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.database.collections import DATASET_VERSIONS
from app.database.repositories.base import BaseRepository


class DatasetVersionRepository(BaseRepository):
    """CRUD for the ``dataset_versions`` collection."""

    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        super().__init__(db, DATASET_VERSIONS)

    async def get_latest_version(self) -> dict[str, Any] | None:
        """Return the most recent dataset version, or ``None``."""
        results = await self.find_many(
            sort=[("created_at", -1)],
            limit=1,
        )
        return results[0] if results else None

    async def add_version(
        self,
        version: str,
        source: str,
        added_images: int,
        added_breeds: list[str],
        total_images: int,
        total_breeds: int,
        notes: str = "",
    ) -> str:
        """Record a new dataset version.

        Parameters
        ----------
        version : str
            Semantic version string (e.g. ``"1.0.0"``).
        source : str
            Dataset source name.
        added_images : int
            Number of images added in this version.
        added_breeds : list[str]
            Breed names added in this version.
        total_images : int
            Running total of images across all versions.
        total_breeds : int
            Running total of unique breeds.
        notes : str
            Optional human-readable notes.

        Returns the new document's ``_id`` as a string.
        """
        doc = {
            "version": version,
            "source": source,
            "num_images": added_images,
            "num_breeds": len(added_breeds),
            "added_images": added_images,
            "added_breeds": added_breeds,
            "total_images": total_images,
            "total_breeds": total_breeds,
            "notes": notes,
        }
        return await self.insert_one(doc)

    async def list_versions(
        self,
        limit: int = 50,
        skip: int = 0,
    ) -> list[dict[str, Any]]:
        """Return all dataset versions, newest first."""
        return await self.find_many(
            sort=[("created_at", -1)],
            limit=limit,
            skip=skip,
        )
