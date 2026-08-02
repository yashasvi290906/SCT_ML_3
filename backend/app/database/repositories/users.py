"""Repository for the ``users`` collection.

Designed for future authentication — no API route consumes this yet.
The repository is ready for integration with a registration/login flow.

Usage::

    repo = UserRepository(db)
    user = await repo.find_by_email("user@example.com")
"""

from __future__ import annotations

from typing import Any

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.database.collections import USERS
from app.database.repositories.base import BaseRepository


class UserRepository(BaseRepository):
    """CRUD for the ``users`` collection (future-ready)."""

    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        super().__init__(db, USERS)

    async def find_by_email(self, email: str) -> dict[str, Any] | None:
        """Find a user by their email address (case-insensitive)."""
        return await self.find_one(
            {"email": {"$regex": f"^{email.strip().lower()}$", "$options": "i"}},
        )

    async def find_by_username(self, username: str) -> dict[str, Any] | None:
        """Find a user by their username (case-insensitive)."""
        return await self.find_one(
            {"username": {"$regex": f"^{username.strip().lower()}$", "$options": "i"}},
        )

    async def create_user(
        self,
        email: str,
        username: str,
        hashed_password: str,
        role: str = "user",
    ) -> str:
        """Create a new user account.

        Returns the new document's ``_id`` as a string.
        """
        doc = {
            "email": email.strip().lower(),
            "username": username.strip().lower(),
            "hashed_password": hashed_password,
            "role": role,
            "is_active": True,
        }
        return await self.insert_one(doc)

    async def deactivate(self, user_id: str) -> bool:
        """Soft-deactivate a user account."""
        modified, _ = await self.update_one(
            {"_id": user_id},
            {"is_active": False},
        )
        return modified
