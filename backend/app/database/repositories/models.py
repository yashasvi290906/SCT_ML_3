"""Repository for the ``model_versions`` collection.

Tracks every trained model snapshot so the team can roll back, audit, and
compare performance across experiments.

Usage::

    repo = ModelVersionRepository(db)
    latest = await repo.get_latest_version()
    vid = await repo.add_version(version="2.0.0", kernel="linear", ...)
"""

from __future__ import annotations

from typing import Any

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.database.collections import MODEL_VERSIONS
from app.database.repositories.base import BaseRepository


class ModelVersionRepository(BaseRepository):
    """CRUD for the ``model_versions`` collection."""

    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        super().__init__(db, MODEL_VERSIONS)

    async def get_latest_version(self) -> dict[str, Any] | None:
        """Return the most recently trained model version, or ``None``."""
        results = await self.find_many(
            sort=[("created_at", -1)],
            limit=1,
        )
        return results[0] if results else None

    async def get_version(self, version: str) -> dict[str, Any] | None:
        """Return a specific model version by version tag."""
        return await self.find_one({"version": version})

    async def add_version(
        self,
        version: str,
        description: str,
        kernel: str,
        accuracy: float | None,
        val_accuracy: float | None,
        dataset_version: str,
        feature_config: dict | None,
        model_path: str,
        model_size_bytes: int | None,
        classes: list[str],
        report: dict | None = None,
    ) -> str:
        """Record a new model version after training.

        Returns the new document's ``_id`` as a string.
        """
        doc = {
            "version": version,
            "description": description,
            "kernel": kernel,
            "accuracy": accuracy,
            "val_accuracy": val_accuracy,
            "dataset_version": dataset_version,
            "feature_config": feature_config or {},
            "model_path": model_path,
            "model_size_bytes": model_size_bytes,
            "classes": classes,
            "is_active": False,
            "report": report,
        }
        return await self.insert_one(doc)

    async def get_active_model(self) -> dict[str, Any] | None:
        """Return the currently deployed (active) model, or ``None``."""
        results = await self.find_many(
            filter={"is_active": True},
            sort=[("created_at", -1)],
            limit=1,
        )
        return results[0] if results else None

    async def set_active(self, version_id: str) -> bool:
        """Set a specific model version as the active model.

        Deactivates all others first, then activates the target.
        Returns ``True`` on success.
        """
        # Deactivate all
        await self.collection.update_many(
            {"is_active": True},
            {"$set": {"is_active": False, "updated_at": self._utcnow()}},
        )
        # Activate target
        modified, _ = await self.update_one(
            filter={"_id": version_id},
            update={"$set": {"is_active": True}},
        )
        return modified

    async def list_versions(
        self,
        limit: int = 20,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List all model versions, newest first."""
        return await self.find_many(
            sort=[("created_at", -1)],
            limit=limit,
            skip=offset,
        )
