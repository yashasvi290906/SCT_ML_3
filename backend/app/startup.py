"""Application startup / shutdown wiring.

Creates the process-wide service singletons, stores them on
``app.state``, and exposes the ``lifespan`` used by :mod:`app.main`.
The legacy module-level ``app.main.prediction_service`` global keeps
pointing at the same instance so pre-existing imports keep working.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.core.logging import configure_logging, get_logger, log_model_event
from app.core.metrics import set_model_info
from app.database import db_manager
from app.database.seed import initialize_database
from app.services.api.explain import ExplainApiService
from app.services.api.prediction import PredictionApiService
from app.services.breed_knowledge import BreedKnowledgeService
from app.services.prediction import PredictionService
from app.telemetry import setup_otel

logger = get_logger("app")


def build_services(app: FastAPI) -> PredictionService:
    """Create all process-wide singletons and attach them to ``app.state``.

    The v1 prediction service reuses the legacy service's engine
    predictor, so the model weights are loaded exactly once per process.
    """
    started = time.perf_counter()
    legacy = PredictionService()
    load_seconds = time.perf_counter() - started
    app.state.prediction_service = legacy
    app.state.prediction_api = PredictionApiService(predictor=legacy.predictor)
    app.state.explain_api = ExplainApiService()
    app.state.knowledge = BreedKnowledgeService()

    if legacy._loaded:
        api = app.state.prediction_api
        set_model_info(
            model=api.model_name,
            version=api.model_version,
            backend=api.backend,
            device=api.device,
            loaded=True,
        )
        # Warm up the forward pass so the first real request doesn't pay
        # for page faults / kernel / autotune initialization (best-effort).
        api.predictor.loader.warmup()
        logger.info(
            "Startup summary: model=%s version=%s backend=%s device=%s breeds=%d "
            "checkpoint=%s load_time=%.2fs",
            api.model_name,
            api.model_version,
            api.backend,
            api.device,
            len(api.class_names),
            settings.MODEL_PATH,
            load_seconds,
        )
        log_model_event("loaded_at_startup", api.model_version)
    else:
        set_model_info(model="N/A", version="?", backend="N/A", device="N/A", loaded=False)
        logger.error(
            "Startup summary: model FAILED to load from %s (load_time=%.2fs). "
            "Prediction and explainability endpoints will return 503 until a "
            "valid checkpoint exists.",
            settings.MODEL_PATH,
            load_seconds,
        )
    logger.info(
        "Explainability service ready: Grad-CAM / Grad-CAM++ / HiResCAM engines are "
        "initialized lazily and cached per method/opacity/colormap (avoids a second "
        "model copy at startup)"
    )
    return legacy


async def shutdown_services(app: FastAPI) -> None:
    """Release model weights and close connections (best effort)."""
    for key in ("prediction_api", "explain_api"):
        service = getattr(app.state, key, None)
        if service is None:
            continue
        try:
            service.close()
        except Exception:  # noqa: BLE001
            logger.debug("Close failed for %s", key, exc_info=True)
    await db_manager.close()
    logger.info("Shutdown complete")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan: configure, wire services, yield, tear down."""
    configure_logging()
    logger.info("Starting %s v%s (%s)", settings.APP_NAME, settings.APP_VERSION, settings.ENVIRONMENT)

    setup_otel()

    legacy = build_services(app)
    # Legacy global kept for `from app.main import prediction_service`
    import app.main as main_module

    main_module.prediction_service = legacy

    await db_manager.connect(settings.MONGODB_URI, settings.MONGODB_DB_NAME)
    await initialize_database()
    try:
        yield
    finally:
        await shutdown_services(app)
