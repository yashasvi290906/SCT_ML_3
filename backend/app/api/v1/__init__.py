"""Versioned production API (``/api/v1``).

Routes are thin: they validate input and call service facades
(:mod:`app.services.api`).  No prediction or inference logic lives here.
"""

from fastapi import APIRouter, HTTPException

from app.api.v1.database_admin import router as database_admin_router
from app.api.v1.explain import router as explain_router
from app.api.v1.health import router as health_router
from app.api.v1.metadata import router as metadata_router
from app.api.v1.predict import router as predict_router
from app.api.v1.system import router as system_router

v1_router = APIRouter()

v1_router.include_router(health_router)
v1_router.include_router(metadata_router)
v1_router.include_router(predict_router)
v1_router.include_router(explain_router)
v1_router.include_router(system_router)
v1_router.include_router(database_admin_router)


@v1_router.api_route(
    "/{full_path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
    include_in_schema=False,
)
async def v1_not_found(full_path: str):
    """Catch-all so unknown /api/v1 paths return the v1 error envelope."""
    raise HTTPException(status_code=404, detail=f"Endpoint not found: /{full_path}")

