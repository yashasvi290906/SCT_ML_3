from fastapi import APIRouter

from app.api.admin import router as admin_router
from app.api.analytics import router as analytics_router
from app.api.auth import router as auth_router
from app.api.breeds import router as breeds_router
from app.api.comparison import router as comparison_router
from app.api.contribution import router as contribution_router
from app.api.dataset import router as dataset_router
from app.api.explainability import router as explainability_router
from app.api.health import router as health_router
from app.api.model import router as model_router
from app.api.prediction import router as prediction_router

router = APIRouter()

router.include_router(health_router)
router.include_router(prediction_router)
router.include_router(explainability_router)
router.include_router(breeds_router)
router.include_router(comparison_router)
router.include_router(contribution_router)
router.include_router(model_router)
router.include_router(admin_router)
router.include_router(dataset_router)
router.include_router(analytics_router)
router.include_router(auth_router)
