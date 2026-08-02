"""Repositories for the ``pending_contributions`` and ``approved_contributions`` collections.

Handles the full contribution lifecycle: submit → review → approve/reject.

Usage::

    pending_repo = PendingContributionRepository(db)
    approved_repo = ApprovedContributionRepository(db)

    cid = await pending_repo.submit(image_url="...", suggested_breed="Persian", ...)
    await pending_repo.approve(cid, reviewer="admin")
"""

from __future__ import annotations

import datetime
from typing import Any

from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId

from app.database.collections import APPROVED_CONTRIBUTIONS, PENDING_CONTRIBUTIONS
from app.database.repositories.base import BaseRepository


class PendingContributionRepository(BaseRepository):
    """CRUD for the ``pending_contributions`` collection."""

    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        super().__init__(db, PENDING_CONTRIBUTIONS)

    async def submit(
        self,
        image_url: str,
        suggested_breed: str,
        species: str,
        confidence: float,
        top_predictions: list[dict[str, Any]],
        contributor_ip: str = "",
    ) -> str:
        """Create a new pending contribution record.

        Returns the new document's ``_id`` as a string.
        """
        doc = {
            "image_url": image_url,
            "suggested_breed": suggested_breed,
            "species": species,
            "confidence": confidence,
            "top_predictions": top_predictions,
            "contributor_ip": contributor_ip,
            "status": "pending",
            "notes": "",
            "reviewed_by": None,
            "reviewed_at": None,
        }
        return await self.insert_one(doc)

    async def find_by_status(
        self,
        status: str = "pending",
        limit: int = 50,
        skip: int = 0,
    ) -> list[dict[str, Any]]:
        """Find contributions by their moderation status."""
        return await self.find_many(
            filter={"status": status},
            sort=[("created_at", -1)],
            limit=limit,
            skip=skip,
        )

    async def approve(
        self,
        contribution_id: str,
        reviewer: str,
    ) -> bool:
        """Approve a pending contribution and copy it to ``approved_contributions``.

        Returns ``True`` if approved, ``False`` if the contribution was not found.
        """
        doc = await self.find_one({"_id": ObjectId(contribution_id)})
        if doc is None:
            return False

        now = datetime.datetime.now(datetime.timezone.utc)
        await self.update_one(
            {"_id": ObjectId(contribution_id)},
            {"status": "approved", "reviewed_by": reviewer, "reviewed_at": now.isoformat()},
        )
        return True

    async def reject(
        self,
        contribution_id: str,
        reviewer: str,
        reason: str = "",
    ) -> bool:
        """Reject a pending contribution.

        Returns ``True`` if rejected, ``False`` if not found.
        """
        doc = await self.find_one({"_id": ObjectId(contribution_id)})
        if doc is None:
            return False

        now = datetime.datetime.now(datetime.timezone.utc)
        await self.update_one(
            {"_id": ObjectId(contribution_id)},
            {
                "status": "rejected",
                "reviewed_by": reviewer,
                "reviewed_at": now.isoformat(),
                "notes": reason,
            },
        )
        return True


class ApprovedContributionRepository(BaseRepository):
    """CRUD for the ``approved_contributions`` collection."""

    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        super().__init__(db, APPROVED_CONTRIBUTIONS)

    async def record_approval(
        self,
        original_id: str,
        image_url: str,
        breed: str,
        species: str,
        verified_by: str,
    ) -> str:
        """Record an approved contribution after review."""
        now = datetime.datetime.now(datetime.timezone.utc)
        doc = {
            "original_contribution_id": original_id,
            "image_url": image_url,
            "breed": breed,
            "species": species,
            "verified_by": verified_by,
            "verified_at": now.isoformat(),
        }
        return await self.insert_one(doc)

    async def find_by_breed(self, breed: str, limit: int = 100) -> list[dict[str, Any]]:
        """Find all approved contributions for a given breed."""
        return await self.find_many(
            filter={"breed": breed},
            sort=[("created_at", -1)],
            limit=limit,
        )
