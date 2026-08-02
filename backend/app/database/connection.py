"""MongoDB connection manager for PetInsight AI.

Provides a single ``DatabaseManager`` singleton wired to FastAPI's
lifespan.  Dependency-injection functions let API routes and services
obtain clean database or repository instances.

Usage in ``app/main.py``::

    from contextlib import asynccontextmanager
    from app.database import db_manager
    from app.core.config import settings

    @asynccontextmanager
    async def lifespan(app):
        await db_manager.connect(settings.MONGODB_URI, settings.MONGODB_DB_NAME)
        yield
        await db_manager.close()

    app = FastAPI(lifespan=lifespan, ...)

Usage in a route::

    from app.database import get_database

    @router.get("/items")
    async def list_items(db=Depends(get_database)):
        ...
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import HTTPException, status
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.core.logging import log_database_event
from app.database.collections import ALL_COLLECTIONS, INDEX_DEFINITIONS

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Central MongoDB connection manager.

    Attributes
    ----------
    _client : AsyncIOMotorClient | None
        The underlying Motor client; ``None`` before ``connect()``.
    _db : AsyncIOMotorDatabase | None
        The resolved database handle; ``None`` before ``connect()``.
    """

    def __init__(self) -> None:
        self._client: AsyncIOMotorClient | None = None
        self._db: AsyncIOMotorDatabase | None = None

    # ── lifecycle ─────────────────────────────────────────────────────

    async def connect(self, uri: str | None, db_name: str) -> None:
        """Open a connection and create indexes.

        If *uri* is ``None`` or empty the call is a no-op (the app
        continues without a database).
        """
        if not uri:
            logger.info("MONGODB_URI not set — skipping database connection")
            log_database_event("skipped", "all", reason="MONGODB_URI not set")
            return

        self._client = AsyncIOMotorClient(
            uri,
            serverSelectionTimeoutMS=5000,
            connectTimeoutMS=5000,
            maxPoolSize=10,
            minPoolSize=1,
            maxIdleTimeMS=30000,
            retryWrites=True,
            retryReads=True,
        )
        self._db = self._client[db_name]

        try:
            await self._client.admin.command("ping")
            logger.info("Connected to MongoDB — database=%s", db_name)
            log_database_event("connected", "all", database=db_name)
        except Exception:
            logger.warning("MongoDB ping failed — will retry on first query")
            log_database_event("connection_failed", "all")
            self._client = None
            self._db = None
            return

        await self._ensure_indexes()

    async def close(self) -> None:
        """Close the underlying Motor client."""
        if self._client is not None:
            self._client.close()
            self._client = None
            self._db = None
            logger.info("MongoDB connection closed")
            log_database_event("disconnected", "all")

    # ── accessors ────────────────────────────────────────────────────

    @property
    def db(self) -> AsyncIOMotorDatabase | None:
        """The active database handle, or ``None`` if not connected."""
        return self._db

    @property
    def is_connected(self) -> bool:
        return self._db is not None

    # ── index management ─────────────────────────────────────────────

    async def _ensure_indexes(self) -> None:
        """Create all indexes declared in ``INDEX_DEFINITIONS``."""
        if self._db is None:
            return

        for collection_name in ALL_COLLECTIONS:
            existing = await self._db[collection_name].index_information()
            for idx_def in INDEX_DEFINITIONS.get(collection_name, []):
                try:
                    keys = idx_def["keys"]
                    options = {k: v for k, v in idx_def.items() if k != "keys"}
                    if any(
                        info.get("name") == options.get("name")
                        for info in existing.values()
                    ):
                        continue
                    await self._db[collection_name].create_index(keys, **options)
                    logger.debug(
                        "Index %s created on %s", options.get("name"), collection_name,
                    )
                except Exception:
                    logger.exception(
                        "Failed to create index %s on %s",
                        idx_def.get("name"), collection_name,
                    )

    async def ensure_indexes(self) -> None:
        """Public helper — re-runs index creation (useful after adding new indexes)."""
        await self._ensure_indexes()


# ── singleton ──────────────────────────────────────────────────────────

db_manager = DatabaseManager()


# ── FastAPI dependencies ───────────────────────────────────────────────

async def get_database() -> AsyncIOMotorDatabase:
    """FastAPI dependency that yields the active database handle.

    Raises
    ------
    RuntimeError
        If the database was never connected (``MONGODB_URI`` not set).
    """
    if db_manager.db is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database not available. Set MONGODB_URI in your .env file."
        )
    return db_manager.db


def _repo_dep(repo_cls: type[Any]) -> type[Any]:
    """Factory that returns a FastAPI-compatible dependency class.

    Usage::

        BreedRepo = _repo_dep(BreedRepository)

        @router.get("/breeds")
        async def list_breeds(repo: BreedRepository = Depends(BreedRepo)):
            ...
    """

    class _RepoWrapper:
        def __init__(self, db: AsyncIOMotorDatabase = None) -> None:
            pass

        async def __call__(self, db: AsyncIOMotorDatabase = None) -> Any:
            return repo_cls(db or await get_database())

    return _RepoWrapper
