import logging
from typing import Any

from fastapi import APIRouter, Depends

from app.database import connection
from app.services.dataset_version import DatasetVersionService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Dataset"])


async def _optional_db():
    """Return the database handle or ``None`` if unavailable."""
    try:
        return await connection.get_database()
    except RuntimeError:
        return None


@router.get(
    "/dataset/version",
    summary="Get current dataset version information",
    responses={
        200: {"description": "Current dataset version returned"},
    },
)
async def get_dataset_version(
    db=Depends(_optional_db),
) -> dict[str, Any]:
    """Return the current dataset version, or a fallback if not available."""
    if db is None:
        return {
            "version_number": "0.0.0",
            "timestamp": None,
            "added_breeds": [],
            "added_images": 0,
            "total_breeds": 0,
            "total_images": 0,
            "message": "Database not available.",
            "history": [],
        }

    svc = DatasetVersionService(db)
    current = await svc.get_current_version()
    history = await svc.get_version_history(limit=100)

    if current is None:
        return {
            "version_number": "0.0.0",
            "timestamp": None,
            "added_breeds": [],
            "added_images": 0,
            "total_breeds": 0,
            "total_images": 0,
            "message": "No dataset versions recorded yet. Start by approving contributions.",
            "history": [],
        }

    return {
        "version_number": current.get("version", "0.0.0"),
        "timestamp": current.get("created_at"),
        "added_breeds": current.get("added_breeds", []),
        "added_images": current.get("added_images", 0),
        "total_breeds": current.get("total_breeds", 0),
        "total_images": current.get("total_images", 0),
        "history": [
            {
                "version": v.get("version"),
                "timestamp": v.get("created_at"),
                "added_images": v.get("added_images", 0),
                "added_breeds": v.get("added_breeds", []),
            }
            for v in history
        ],
    }
