"""Versioned database admin endpoints: status + reseed.

Both routes go through repositories/seed services only — no raw MongoDB
queries in route handlers.  ``/reseed`` is admin-protected and restricted
to development environments; it is the only way to rebuild the seed
collections without manual Atlas edits.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel

from app.core.auth import admin_required
from app.core.config import settings
from app.core.dependencies import admin_rate_limit
from app.database import get_database
from app.database.collections import ALL_COLLECTIONS, BREEDS, DATASET_VERSIONS, MODEL_VERSIONS
from app.database.repositories.base import BaseRepository
from app.database.seed import reseed_database, utc_now_iso

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin/database", tags=["Database Admin (v1)"])


class DatabaseStatusResponse(BaseModel):
    """Snapshot of the MongoDB layer: counts, indexes, initialization state."""

    collections: dict[str, int]
    initialized: bool
    indexes: dict[str, list[str]]
    updated_at: str


class ReseedResponse(BaseModel):
    """Result of a database reseed."""

    success: bool
    message: str
    collections: dict[str, int]


@router.get(
    "/status",
    response_model=DatabaseStatusResponse,
    summary="MongoDB initialization status",
    description="Per-collection document counts, index inventory, and whether "
    "the seed collections hold the baseline data.",
)
async def database_status(
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> DatabaseStatusResponse:
    collections: dict[str, int] = {}
    for name in ALL_COLLECTIONS:
        repo = BaseRepository(db, name)
        collections[name] = await repo.count()

    indexes: dict[str, list[str]] = {}
    for name in ALL_COLLECTIONS:
        info = await db[name].index_information()
        indexes[name] = sorted(k for k in info if k != "_id_")

    initialized = (
        collections.get(BREEDS, 0) >= 37
        and collections.get(MODEL_VERSIONS, 0) >= 1
        and collections.get(DATASET_VERSIONS, 0) >= 1
    )

    return DatabaseStatusResponse(
        collections=collections,
        initialized=initialized,
        indexes=indexes,
        updated_at=utc_now_iso(),
    )


@router.post(
    "/reseed",
    response_model=ReseedResponse,
    summary="Rebuild seed collections (development only)",
    description="Drops breeds, model_versions, and dataset_versions, recreates "
    "indexes, and re-inserts the baseline data.  Requires admin credentials "
    "when AUTH_REQUIRED=true and is blocked outside development.",
    dependencies=[Depends(admin_required), Depends(admin_rate_limit)],
    responses={
        403: {"description": "Reseed is only allowed in the development environment"},
        503: {"description": "Database not connected"},
    },
)
async def database_reseed(
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> ReseedResponse:
    if settings.ENVIRONMENT.lower() != "development":
        raise HTTPException(
            status_code=403,
            detail="Reseed is only allowed in the development environment",
        )
    counts = await reseed_database(db)
    logger.info("Database reseeded", extra={"counts": counts})
    return ReseedResponse(
        success=True,
        message="Database reseeded: breeds, model versions, and dataset versions "
                "rebuilt from baseline sources.",
        collections=counts,
    )
