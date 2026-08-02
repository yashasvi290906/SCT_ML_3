"""Automatic, idempotent MongoDB seeding for PetInsight AI.

Runs on every startup (see ``app.startup.lifespan``) and guarantees the
``breeds``, ``model_versions``, and ``dataset_versions`` collections hold
exactly one copy of the production baseline data:

- 37 breed documents — one per model class, sourced from
  ``knowledge/breeds.json`` and filtered to the deployed model's classes.
- One model version record for the deployed PyTorch checkpoint, built from
  ``ml/pytorch/checkpoints/training_metadata.json``.
- One dataset version record from ``datasets/metadata/dataset_statistics.json``.

Seeding is idempotent: collections that already contain documents are left
untouched, so restarts never create duplicates.  ``reseed_database`` drops
the seed collections and rebuilds them (admin endpoint only).

Indexes are declared in :mod:`app.database.collections` and are (re)created
here after seeding; JSON schema validators are applied best-effort because
not every MongoDB driver/emulator supports ``collMod``.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.config.dataset import dataset_config
from app.database.collections import (
    ALL_COLLECTIONS,
    BREEDS,
    DATASET_VERSIONS,
    INDEX_DEFINITIONS,
    MODEL_VERSIONS,
    SCHEMA_VALIDATIONS,
)

logger = logging.getLogger(__name__)

# ── paths (backend project root) ───────────────────────────────────────

_BACKEND_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_PATH = _BACKEND_ROOT / "knowledge" / "breeds.json"
FEATURE_METADATA_PATH = _BACKEND_ROOT / "datasets" / "processed" / "feature_metadata.json"
DATASET_STATISTICS_PATH = _BACKEND_ROOT / "datasets" / "metadata" / "dataset_statistics.json"
PYTORCH_METADATA_PATH = _BACKEND_ROOT / "ml" / "pytorch" / "checkpoints" / "training_metadata.json"
PYTORCH_MODEL_PATH = _BACKEND_ROOT / "ml" / "pytorch" / "checkpoints" / "best_model.pth"

MODEL_SEED_VERSION = "1.0.0"
DATASET_SEED_VERSION = "1.0.0"

SEED_COLLECTIONS = [BREEDS, MODEL_VERSIONS, DATASET_VERSIONS]


# ── seed data builders ─────────────────────────────────────────────────

def load_model_class_names() -> list[str]:
    """Return the deployed model's class names in model order.

    The production loader (``ml.pytorch.inference``) reads class names from
    ``datasets/processed/feature_metadata.json``, so this mirrors it.
    """
    with open(FEATURE_METADATA_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    names = meta.get("breeds", [])
    if not names:
        raise RuntimeError(f"No breed list in {FEATURE_METADATA_PATH.name}")
    return names


def build_breed_seed_docs() -> list[dict[str, Any]]:
    """Build one breed document per model class from the knowledge catalogue.

    Every model class must have a knowledge entry; a missing entry is a
    data-quality error and fails startup loudly instead of inserting a
    placeholder.
    """
    with open(KNOWLEDGE_PATH, encoding="utf-8") as f:
        knowledge = json.load(f)
    by_name = {entry["name"]: entry for entry in knowledge}

    docs: list[dict[str, Any]] = []
    for name in load_model_class_names():
        entry = by_name.get(name)
        if entry is None:
            raise RuntimeError(
                f"Model class '{name}' has no entry in {KNOWLEDGE_PATH.name} — "
                "add one before seeding."
            )
        doc = {k: v for k, v in entry.items() if v is not None}
        doc["species"] = doc.get("species", "").lower()
        if doc["species"] not in ("cat", "dog"):
            raise RuntimeError(f"Breed '{name}' has invalid species {doc['species']!r}")
        docs.append(doc)
    return docs


def build_model_seed_docs() -> list[dict[str, Any]]:
    """Build the model version record for the deployed PyTorch checkpoint."""
    with open(PYTORCH_METADATA_PATH, encoding="utf-8") as f:
        meta = json.load(f)

    model_path = "ml/pytorch/checkpoints/best_model.pth"
    size_bytes = None
    if PYTORCH_MODEL_PATH.is_file():
        size_bytes = PYTORCH_MODEL_PATH.stat().st_size

    classes = load_model_class_names()
    config_keys = [
        "model_name", "image_size", "batch_size", "stage1_lr", "stage2_cls_lr",
        "stage2_backbone_lr", "label_smoothing", "mixup_alpha", "cutmix_alpha",
        "ema_decay", "unfreeze_ratio",
    ]
    metric_keys = [
        "best_val_acc", "final_val_acc", "final_train_acc", "generalization_gap",
        "n_train", "n_val", "n_test", "training_completed",
    ]

    doc = {
        "version": MODEL_SEED_VERSION,
        "description": (
            f"PyTorch {meta.get('model_name', 'efficientnet_b0')} — Oxford-IIIT Pet "
            f"subset ({len(classes)} breeds). Baseline seeded from training metadata."
        ),
        "kernel": "",
        "accuracy": meta.get("best_val_acc"),
        "val_accuracy": meta.get("final_val_acc"),
        "dataset_version": DATASET_SEED_VERSION,
        "feature_config": {k: meta[k] for k in config_keys if k in meta},
        "model_path": model_path,
        "model_size_bytes": size_bytes,
        "classes": classes,
        "is_active": True,
        "report": {k: meta[k] for k in metric_keys if k in meta},
    }
    return [doc]


def build_dataset_seed_docs() -> list[dict[str, Any]]:
    """Build the baseline dataset version record from dataset statistics."""
    with open(DATASET_STATISTICS_PATH, encoding="utf-8") as f:
        stats = json.load(f)

    total_images = int(stats.get("total_images", dataset_config.NUM_IMAGES))
    total_breeds = int(stats.get("total_breeds", dataset_config.NUM_BREEDS))

    doc = {
        "version": DATASET_SEED_VERSION,
        "source": stats.get("dataset", dataset_config.SOURCE_NAME),
        "num_images": total_images,
        "num_breeds": total_breeds,
        "added_images": total_images,
        "added_breeds": [],
        "total_images": total_images,
        "total_breeds": total_breeds,
        "train_split": dataset_config.TRAIN_SPLIT,
        "val_split": dataset_config.VAL_SPLIT,
        "test_split": dataset_config.TEST_SPLIT,
        "checksum": "",
        "notes": (
            f"Baseline {stats.get('dataset', 'Oxford-IIIT Pet Dataset')} — "
            f"{total_images} images across {total_breeds} breeds."
        ),
    }
    return [doc]


# ── lifecycle helpers ──────────────────────────────────────────────────

async def _count(db: AsyncIOMotorDatabase, collection: str) -> int:
    return await db[collection].count_documents({})


async def _ensure_indexes(db: AsyncIOMotorDatabase) -> None:
    """Create all indexes declared in ``INDEX_DEFINITIONS``."""
    for collection_name in ALL_COLLECTIONS:
        try:
            existing = await db[collection_name].index_information()
        except Exception:
            existing = {}
        for idx_def in INDEX_DEFINITIONS.get(collection_name, []):
            try:
                keys = idx_def["keys"]
                options = {k: v for k, v in idx_def.items() if k != "keys"}
                if any(
                    info.get("name") == options.get("name")
                    for info in existing.values()
                ):
                    continue
                await db[collection_name].create_index(keys, **options)
                logger.debug(
                    "Index %s created on %s", options.get("name"), collection_name,
                )
            except Exception:
                logger.exception(
                    "Failed to create index %s on %s",
                    idx_def.get("name"), collection_name,
                )


async def _apply_schema_validators(db: AsyncIOMotorDatabase) -> None:
    """Apply JSON schema validators (best effort — some drivers lack ``collMod``)."""
    for collection, spec in SCHEMA_VALIDATIONS.items():
        try:
            await db.command({"collMod": collection, **spec})
            logger.debug("Schema validator applied to %s", collection)
        except Exception:
            logger.warning(
                "Could not apply schema validator to %s (unsupported by this "
                "MongoDB driver/emulator) — continuing without it",
                collection,
            )


async def _seed_collection(
    db: AsyncIOMotorDatabase,
    collection: str,
    docs: list[dict[str, Any]],
) -> int:
    """Insert *docs* into *collection*, tolerating duplicate-key races.

    Returns the number of documents now present in the collection.
    """
    try:
        await db[collection].insert_many(docs)
    except Exception:
        logger.warning(
            "Bulk insert into %s failed (possible duplicate-key race) — "
            "rechecking existing documents", collection,
        )
    return await _count(db, collection)


# ── public API ─────────────────────────────────────────────────────────

async def initialize_database(
    db: AsyncIOMotorDatabase | None = None,
) -> dict[str, int]:
    """Connect-free seeding routine: ensure collections, indexes, baseline data.

    Idempotent: collections that already contain documents are left
    untouched.  Returns per-collection document counts for the seed
    collections.  Logs the startup sequence ("Checking database..." →
    "Inserted 37 breeds" / "Database ready", etc.).
    """
    if db is None:
        from app.database.connection import db_manager

        db = db_manager.db
    if db is None:
        logger.info("MongoDB not configured — skipping database initialization")
        return {}

    logger.info("Checking database...")

    counts: dict[str, int] = {}
    seeded_any = False

    if await _count(db, BREEDS) == 0:
        logger.info("Breeds collection empty")
        logger.info("Seeding breeds...")
        docs = build_breed_seed_docs()
        counts[BREEDS] = await _seed_collection(db, BREEDS, docs)
        logger.info("Inserted %d breeds", counts[BREEDS])
        seeded_any = True
    else:
        counts[BREEDS] = await _count(db, BREEDS)
        logger.info("Breeds collection already seeded (%d breeds)", counts[BREEDS])

    if await _count(db, MODEL_VERSIONS) == 0:
        await _seed_collection(db, MODEL_VERSIONS, build_model_seed_docs())
        logger.info("Inserted model version")
        counts[MODEL_VERSIONS] = 1
        seeded_any = True
    else:
        counts[MODEL_VERSIONS] = await _count(db, MODEL_VERSIONS)
        logger.info("Model versions already present — skipping seed")

    if await _count(db, DATASET_VERSIONS) == 0:
        await _seed_collection(db, DATASET_VERSIONS, build_dataset_seed_docs())
        logger.info("Inserted dataset version")
        counts[DATASET_VERSIONS] = 1
        seeded_any = True
    else:
        counts[DATASET_VERSIONS] = await _count(db, DATASET_VERSIONS)
        logger.info("Dataset versions already present — skipping seed")

    await _ensure_indexes(db)
    logger.info("Indexes created")
    await _apply_schema_validators(db)

    if not seeded_any:
        logger.info("Database already initialized")
    logger.info("Database ready")

    return counts


async def reseed_database(
    db: AsyncIOMotorDatabase | None = None,
) -> dict[str, int]:
    """Drop the seed collections and rebuild them from scratch (admin only)."""
    if db is None:
        from app.database.connection import db_manager

        db = db_manager.db
    if db is None:
        raise RuntimeError("Database is not connected — cannot reseed")

    logger.info("Reseeding database collections...")
    for collection in SEED_COLLECTIONS:
        await db.drop_collection(collection)
        logger.debug("Dropped collection %s", collection)
    return await initialize_database(db)


def utc_now_iso() -> str:
    """ISO-8601 UTC timestamp (for status endpoints)."""
    return datetime.now(timezone.utc).isoformat()
