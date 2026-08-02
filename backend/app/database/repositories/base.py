"""Reusable async CRUD repository for PetInsight AI's MongoDB layer.

Every MongoDB collection gets a concrete repository that inherits from
``BaseRepository``, which provides:

- Generic ``find_one``, ``find_many``, ``count``, ``insert_one``,
  ``insert_many``, ``update_one``, ``upsert_one``, ``delete_one``,
  ``aggregate``, and ``paginate`` methods.
- Automatic ``created_at`` / ``updated_at`` timestamps.
- An ``exists`` shortcut for simple existence checks.

Usage::

    from app.database.repositories import BaseRepository

    repo = BaseRepository(db, "my_collection")
    doc = await repo.find_one({"_id": some_id})
    new_id = await repo.insert_one({"name": "hello"})
"""

from __future__ import annotations

import datetime
from typing import Any

from motor.motor_asyncio import AsyncIOMotorCollection, AsyncIOMotorDatabase
from bson import ObjectId


class BaseRepository:
    """Generic CRUD for a single MongoDB collection.

    Parameters
    ----------
    db : AsyncIOMotorDatabase
        The Motor database handle (obtained via ``get_database()``).
    collection_name : str
        The collection to operate on.
    """

    def __init__(self, db: AsyncIOMotorDatabase, collection_name: str) -> None:
        self.collection: AsyncIOMotorCollection = db[collection_name]
        self._name = collection_name

    # ── helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _utcnow() -> datetime.datetime:
        return datetime.datetime.now(datetime.timezone.utc)

    @staticmethod
    def _set_id(doc: dict) -> dict:
        """Convert ``_id`` string back to ObjectId for query filters."""
        if isinstance(doc.get("_id"), str):
            doc["_id"] = ObjectId(doc["_id"])
        return doc

    def _project(self, fields: list[str] | None = None) -> dict[str, int] | None:
        if fields is None:
            return None
        return {f: 1 for f in fields} | {"_id": 0}

    # ── read ──────────────────────────────────────────────────────────

    async def find_one(
        self,
        filter: dict,
        projection: dict | None = None,
    ) -> dict[str, Any] | None:
        """Return a single document matching *filter*, or ``None``.

        Use *projection* to limit returned fields: ``{"name": 1, "species": 1}``.
        """
        return await self.collection.find_one(self._set_id(filter), projection)

    async def find_by_id(
        self,
        doc_id: str,
        projection: dict | None = None,
    ) -> dict[str, Any] | None:
        """Find a document by its ``_id`` string, with optional field projection.

        Avoids loading the full document when only a few fields are needed.
        Uses a hint if projection is specified so MongoDB can use covered queries.
        """
        filt: dict[str, Any] = {"_id": ObjectId(doc_id)}
        kwargs: dict[str, Any] = {}
        if projection is not None:
            kwargs["projection"] = projection
        return await self.collection.find_one(filt, **kwargs)

    async def find_many(
        self,
        filter: dict | None = None,
        sort: list[tuple[str, int]] | None = None,
        limit: int = 0,
        skip: int = 0,
        projection: dict | None = None,
    ) -> list[dict[str, Any]]:
        """Return all documents matching *filter*."""
        cursor = self.collection.find(filter or {}, projection)
        if sort:
            cursor = cursor.sort(sort)
        if skip:
            cursor = cursor.skip(skip)
        if limit:
            cursor = cursor.limit(limit)
        return await cursor.to_list(length=limit or None)

    async def find_one_light(
        self,
        filter: dict,
        fields: list[str],
    ) -> dict[str, Any] | None:
        """Return a single document with only the specified *fields*.

        Minimises network transfer by projecting only the fields needed.
        """
        projection = {f: 1 for f in fields}
        if "_id" not in fields:
            projection["_id"] = 0
        return await self.collection.find_one(self._set_id(filter), projection)

    async def paginate(
        self,
        filter: dict | None = None,
        sort: list[tuple[str, int]] | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return (*results*, *total_count*) for a paginated query."""
        total = await self.count(filter)
        results = await self.find_many(
            filter=filter,
            sort=sort,
            skip=(page - 1) * page_size,
            limit=page_size,
        )
        return results, total

    async def count(self, filter: dict | None = None, hint: list[tuple[str, int]] | None = None) -> int:
        """Count documents matching *filter*."""
        opts: dict[str, Any] = {}
        if hint:
            opts["hint"] = hint
        return await self.collection.count_documents(filter or {}, **opts)

    async def exists(self, filter: dict) -> bool:
        """Return ``True`` if at least one document matches *filter*."""
        return await self.collection.count_documents(self._set_id(filter), limit=1) > 0

    # ── write ─────────────────────────────────────────────────────────

    async def insert_one(self, document: dict) -> str:
        """Insert a single document and return its ``_id`` as a string."""
        doc = {**document, "created_at": self._utcnow(), "updated_at": self._utcnow()}
        result = await self.collection.insert_one(doc)
        return str(result.inserted_id)

    async def insert_many(self, documents: list[dict]) -> list[str]:
        """Insert multiple documents and return their ``_id`` strings."""
        now = self._utcnow()
        docs = [{**d, "created_at": now, "updated_at": now} for d in documents]
        result = await self.collection.insert_many(docs)
        return [str(oid) for oid in result.inserted_ids]

    async def update_one(
        self,
        filter: dict,
        update: dict,
        upsert: bool = False,
    ) -> tuple[bool, str | None]:
        """Update one document.

        Returns
        -------
        (modified, id_string)
            *modified* is ``True`` if a document was changed (or upserted).
            *id_string* is the ``_id`` of the affected document (useful
            when *upsert* is ``True``).
        """
        set_on_insert = {"created_at": self._utcnow()}
        patch = {"$set": {**update, "updated_at": self._utcnow()}, "$setOnInsert": set_on_insert}
        result = await self.collection.update_one(
            self._set_id(filter), patch, upsert=upsert,
        )
        modified = result.modified_count > 0 or result.upserted_id is not None
        upserted_id = str(result.upserted_id) if result.upserted_id else None
        return modified, upserted_id

    async def delete_one(self, filter: dict) -> bool:
        """Delete one document matching *filter*.  Returns ``True`` if deleted."""
        result = await self.collection.delete_one(self._set_id(filter))
        return result.deleted_count > 0

    # ── aggregation ───────────────────────────────────────────────────

    async def aggregate(self, pipeline: list[dict]) -> list[dict[str, Any]]:
        """Run an aggregation pipeline and return the full result list."""
        cursor = self.collection.aggregate(pipeline)
        return await cursor.to_list(length=None)
