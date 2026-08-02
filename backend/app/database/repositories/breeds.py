"""Repository for the ``breeds`` collection.

Replaces the JSON-backed ``BreedKnowledgeService`` once the breed
data is seeded into MongoDB.

Usage::

    repo = BreedRepository(db)
    breed = await repo.find_by_name("Persian Cat")
    results = await repo.search(species="cat", energy_level="low")
"""

from __future__ import annotations

import re
from typing import Any

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.database.collections import BREEDS
from app.database.repositories.base import BaseRepository


class BreedRepository(BaseRepository):
    """CRUD and search for the ``breeds`` collection."""

    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        super().__init__(db, BREEDS)

    async def find_by_name(self, name: str) -> dict[str, Any] | None:
        """Find a breed by exact/prefix/word-intersection match on ``name``.

        Resolution order (case-insensitive):
        1. Exact match on ``name``.
        2. Prefix match — query starts breed name or breed name starts with query.
        3. Word-intersection — any word in query matches any word in breed name.

        Uses a single projection query to avoid repeated disk reads.
        """
        name_lower = name.strip().lower()

        # exact match
        doc = await self.collection.find_one(
            {"name": re.compile(f"^{re.escape(name_lower)}$", re.IGNORECASE)},
        )
        if doc:
            return doc

        # prefix match — collect names in one pass, then fetch
        all_names = await self.collection.find(
            {},
            {"name": 1},
        ).to_list(length=None)

        matched_id = None
        for entry in all_names:
            bname = entry["name"].lower()
            if bname.startswith(name_lower) or name_lower.startswith(bname):
                matched_id = entry["_id"]
                break

        if matched_id is None:
            # word-intersection match
            name_words = set(name_lower.split())
            for entry in all_names:
                bname_words = set(entry["name"].lower().split())
                if name_words & bname_words:
                    matched_id = entry["_id"]
                    break

        if matched_id is not None:
            return await self.find_by_id(str(matched_id))

        return None

    async def search(
        self,
        query: str = "",
        species: str | None = None,
        energy_level: str | None = None,
        trainability: str | None = None,
        apartment_friendly: bool | None = None,
        good_with_children: bool | None = None,
        good_with_other_pets: bool | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Search breeds by keyword and optional filters.

        Parameters
        ----------
        query : str
            Free-text keyword matched against name, temperament, and origin.
        species, energy_level, trainability : str, optional
            Exact-match filters.
        apartment_friendly, good_with_children, good_with_other_pets : bool, optional
            Boolean filters.
        limit : int
            Maximum results (default 20, max 100).

        Returns
        -------
        list[dict]
            Matching documents sorted alphabetically by name.
        """
        pipeline: list[dict[str, Any]] = []

        match: dict[str, Any] = {}
        if species:
            match["species"] = species
        if energy_level:
            match["energy_level"] = energy_level
        if trainability:
            match["trainability"] = trainability
        if apartment_friendly is not None:
            match["apartment_friendly"] = apartment_friendly
        if good_with_children is not None:
            match["good_with_children"] = good_with_children
        if good_with_other_pets is not None:
            match["good_with_other_pets"] = good_with_other_pets

        q = query.strip().lower()
        if q:
            match["$or"] = [
                {"name": {"$regex": re.escape(q), "$options": "i"}},
                {"temperament": {"$regex": re.escape(q), "$options": "i"}},
                {"origin": {"$regex": re.escape(q), "$options": "i"}},
                {"interesting_facts": {"$regex": re.escape(q), "$options": "i"}},
            ]

        if match:
            pipeline.append({"$match": match})

        pipeline.append({"$sort": {"name": 1}})
        pipeline.append({"$limit": min(limit, 100)})

        cursor = self.collection.aggregate(pipeline)
        return await cursor.to_list(length=None)

    async def compare(self, names: list[str]) -> tuple[list[dict], list[str]]:
        """Compare two or more breeds side-by-side.

        Returns
        -------
        (breed_docs, shared_trait_keys)
            *breed_docs* is the full documents for every matched breed name.
            *shared_trait_keys* lists field names whose values are identical
            across all matched breeds.
        """
        if not names:
            return [], []

        matched: list[dict] = []
        for name in names:
            doc = await self.find_by_name(name)
            if doc:
                matched.append(doc)

        comparison_fields = [
            "origin", "country", "lifespan", "energy_level", "trainability",
            "grooming_needs", "apartment_friendly", "good_with_children",
            "good_with_other_pets", "climate_suitability",
        ]

        shared: list[str] = []
        if len(matched) > 1:
            for key in comparison_fields:
                values = {str(doc.get(key)) for doc in matched}
                if len(values) == 1:
                    shared.append(key)

        return matched, shared
