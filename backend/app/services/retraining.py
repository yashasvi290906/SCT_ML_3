from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.logging import get_logger, log_model_event, log_database_event
from app.database.repositories.datasets import DatasetVersionRepository
from app.database.repositories.models import ModelVersionRepository
from app.features.pipeline import generate_features
from ml.training.config import TrainingConfig, training_config as default_training_config
from ml.training.pipeline import train_model

logger = get_logger("retrain")


class RetrainingService:
    """Orchestrates the full retraining pipeline.

    Workflow
    --------
    1. Regenerate features from current raw dataset
    2. Train a new SVM model
    3. Evaluate and build comparison report
    4. Save version record to MongoDB (for ``full`` mode)
    5. Return report (always), model artifacts (full mode only)
    """

    def __init__(self, db: AsyncIOMotorDatabase | None = None) -> None:
        self._db = db
        self._model_repo = ModelVersionRepository(db) if db else None
        self._ds_repo = DatasetVersionRepository(db) if db else None

    async def run(
        self,
        mode: str = "dry_run",
        training_config: TrainingConfig | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Execute the retraining pipeline.

        Parameters
        ----------
        mode : str
            ``"dry_run"`` — generate report without saving artifacts.
            ``"full"`` — generate features, train, save model + version.
        training_config : TrainingConfig, optional
            Override training hyper-parameters.
        notes : str
            Optional notes stored with model version.

        Returns
        -------
        report : dict
            Full retraining report with dataset stats, metrics, comparison.
        """
        cfg = training_config or default_training_config
        start = time.perf_counter()

        report: dict[str, Any] = {
            "dataset": {},
            "previous_model": None,
            "new_model": None,
            "comparison": None,
            "training_time_seconds": 0.0,
            "model_version": "",
            "model_id": "",
        }

        # ── 1. Feature regeneration ──────────────────────────────────
        logger.info("[Retrain] Regenerating features from raw dataset")
        feat_result = generate_features()
        report["dataset"] = {
            "n_samples": feat_result.n_samples,
            "n_features": feat_result.n_features,
            "n_breeds": feat_result.n_breeds,
            "n_skipped": feat_result.n_skipped,
            "breeds": sorted(feat_result.breed_to_idx.keys()),
            "elapsed_seconds": feat_result.elapsed_seconds,
        }
        logger.info(
            "[Retrain] Features: %d samples x %d features, %d breeds",
            feat_result.n_samples,
            feat_result.n_features,
            feat_result.n_breeds,
        )

        if feat_result.n_samples == 0:
            return {
                **report,
                "dataset": {"error": "No samples found — cannot retrain"},
            }

        # ── 2. Previous model snapshot ───────────────────────────────
        prev_model = None
        if self._model_repo:
            prev_model = await self._model_repo.get_active_model()
        if prev_model:
            report["previous_model"] = {
                "version": prev_model.get("version", ""),
                "accuracy": prev_model.get("accuracy"),
                "val_accuracy": prev_model.get("val_accuracy"),
                "dataset_version": prev_model.get("dataset_version", ""),
                "kernel": prev_model.get("kernel", ""),
                "classes": prev_model.get("classes", []),
                "created_at": str(prev_model.get("created_at", "")),
            }
            logger.info("[Retrain] Previous active model: v%s", prev_model.get("version"))

        # ── 3. Bump version ──────────────────────────────────────────
        new_version = self._bump_model_version(prev_model)

        # Set version on training config so metadata is consistent
        cfg.version = new_version

        # ── 4. Train model ───────────────────────────────────────────
        logger.info("[Retrain] Training model (version=%s, kernel=%s)", new_version, cfg.kernel)
        result = train_model(config=cfg)

        report["new_model"] = {
            "version": new_version,
            "kernel": cfg.kernel,
            "accuracy": result.metrics.get("test_accuracy"),
            "val_accuracy": result.metrics.get("val_accuracy"),
            "metrics": result.metrics,
            "cv_mean": round(float(np.mean(result.cv_scores)), 4) if result.cv_scores else None,
            "cv_std": round(float(np.std(result.cv_scores)), 4) if result.cv_scores else None,
            "n_train": result.n_train,
            "n_val": result.n_val,
            "n_test": result.n_test,
            "n_features": result.n_features,
            "n_classes": result.n_classes,
            "classes": result.label_encoder.classes_.tolist() if result.label_encoder else [],
            "training_time": round(result.training_time, 2),
            "model_path": result.model_path,
            "model_size_bytes": Path(result.model_path).stat().st_size if result.model_path else 0,
        }

        report["training_time_seconds"] = round(time.perf_counter() - start, 2)

        # ── 5. Comparison vs previous ────────────────────────────────
        if prev_model and report["new_model"]:
            prev_acc = prev_model.get("accuracy") or 0
            new_acc = report["new_model"]["accuracy"] or 0
            report["comparison"] = {
                "accuracy_delta": round(new_acc - prev_acc, 4),
                "prev_version": prev_model.get("version", ""),
                "new_version": new_version,
                "prev_accuracy": prev_acc,
                "new_accuracy": new_acc,
                "prev_val_accuracy": prev_model.get("val_accuracy"),
                "new_val_accuracy": report["new_model"]["val_accuracy"],
                "prev_classes": len(prev_model.get("classes", [])),
                "new_classes": report["new_model"]["n_classes"],
            }

        if mode != "full":
            logger.info("[Retrain] Dry-run complete — no artifacts saved")
            return report

        # ── 6. Save to MongoDB (full mode only) ──────────────────────
        if not self._model_repo:
            logger.warning("[Retrain] No DB available — skipping version record")
            return report

        ds_version = ""
        if self._ds_repo:
            latest_ds = await self._ds_repo.get_latest_version()
            if latest_ds:
                ds_version = latest_ds.get("version", "")

        feat_metadata: dict[str, Any] = {}
        if feat_result.metadata_path:
            try:
                with open(feat_result.metadata_path) as f:
                    feat_metadata = json.load(f)
            except Exception:
                pass

        model_id = await self._model_repo.add_version(
            version=new_version,
            description=f"Auto-retrained (kernel={cfg.kernel}, C={cfg.C})" + (f" — {notes}" if notes else ""),
            kernel=cfg.kernel,
            accuracy=result.metrics.get("test_accuracy"),
            val_accuracy=result.metrics.get("val_accuracy"),
            dataset_version=ds_version,
            feature_config={
                "n_samples": feat_result.n_samples,
                "n_features": feat_result.n_features,
                "n_breeds": feat_result.n_breeds,
                "hog_config": feat_metadata.get("hog_config"),
            },
            model_path=result.model_path,
            model_size_bytes=Path(result.model_path).stat().st_size if result.model_path else 0,
            classes=result.label_encoder.classes_.tolist() if result.label_encoder else [],
            report=report,
        )

        report["model_version"] = new_version
        report["model_id"] = model_id

        logger.info("[Retrain] Model v%s saved (id=%s)", new_version, model_id)
        return report

    @staticmethod
    def _bump_model_version(
        prev_model: dict[str, Any] | None,
    ) -> str:
        """Bump the model version.

        If no previous model exists, start at ``1.0.0``.
        Otherwise increment the patch number (``1.0.0`` → ``1.0.1``).
        """
        if prev_model is None:
            return "1.0.0"
        prev = prev_model.get("version", "0.0.0")
        parts = prev.split(".")
        major = int(parts[0]) if len(parts) > 0 else 0
        minor = int(parts[1]) if len(parts) > 1 else 0
        patch = int(parts[2]) if len(parts) > 2 else 0
        return f"{major}.{minor}.{patch + 1}"

