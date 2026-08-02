"""Collection name constants and schema documentation for PetInsight AI.

Every collection in the MongoDB ``petinsight_ai`` database is declared here
with its purpose, document shape, and index strategy.

Usage:
    from app.database.collections import BREEDS, BreedsSchema

    await db[BREEDS].insert_one(BreedsSchema.sample())
"""

from dataclasses import dataclass, field
from typing import Any


# ── Collection Name Constants ──────────────────────────────────────────

BREEDS = "breeds"
"""Central catalogue of pet breeds (replaces ``knowledge/breeds.json``)."""

PENDING_CONTRIBUTIONS = "pending_contributions"
"""User-submitted image-plus-breed samples awaiting moderation."""

APPROVED_CONTRIBUTIONS = "approved_contributions"
"""Reviewed and accepted contributions ready to seed retraining."""

MODEL_VERSIONS = "model_versions"
"""Versioned ML model snapshots (config, accuracy, artifact path)."""

DATASET_VERSIONS = "dataset_versions"
"""Dataset provenance records (split ratios, checksum, source)."""

USERS = "users"
"""User accounts.  Designed for future auth — no routes consume this yet."""

ANALYTICS_EVENTS = "analytics_events"
"""Raw analytics events (predictions, contributions, searches) for dashboard aggregation."""

ALL_COLLECTIONS = [
    BREEDS,
    PENDING_CONTRIBUTIONS,
    APPROVED_CONTRIBUTIONS,
    MODEL_VERSIONS,
    DATASET_VERSIONS,
    USERS,
    ANALYTICS_EVENTS,
]

# ── Index Definitions ──────────────────────────────────────────────────

INDEX_DEFINITIONS: dict[str, list[dict[str, Any]]] = {
    BREEDS: [
        {"keys": [("name", 1)], "unique": True, "name": "idx_breed_name"},
        {"keys": [("species", 1)], "name": "idx_species"},
    ],
    PENDING_CONTRIBUTIONS: [
        {"keys": [("status", 1)], "name": "idx_status"},
        {"keys": [("created_at", -1)], "name": "idx_created_at_desc"},
        {
            # Admin list: filter by status, ordered newest first
            "keys": [("status", 1), ("created_at", -1)],
            "name": "idx_status_created_at",
        },
    ],
    APPROVED_CONTRIBUTIONS: [
        {"keys": [("status", 1)], "name": "idx_status"},
        {"keys": [("created_at", -1)], "name": "idx_created_at_desc"},
        {"keys": [("verified_at", -1)], "name": "idx_verified_at_desc"},
    ],
    MODEL_VERSIONS: [
        {"keys": [("created_at", -1)], "name": "idx_created_at_desc"},
        {"keys": [("version", 1)], "unique": True, "name": "idx_version"},
    ],
    DATASET_VERSIONS: [
        {"keys": [("created_at", -1)], "name": "idx_created_at_desc"},
        {"keys": [("version", 1)], "unique": True, "name": "idx_version"},
    ],
    USERS: [
        {"keys": [("email", 1)], "unique": True, "name": "idx_email"},
        {"keys": [("username", 1)], "unique": True, "name": "idx_username", "sparse": True},
        {"keys": [("created_at", -1)], "name": "idx_created_at_desc"},
    ],
    ANALYTICS_EVENTS: [
        {"keys": [("event_type", 1), ("timestamp", -1)], "name": "idx_event_type_ts"},
        # Overview pipeline: $match event_type=prediction, $group by recognized
        {"keys": [("event_type", 1), ("recognized", 1)], "name": "idx_event_type_recognized"},
        {"keys": [("breed", 1)], "name": "idx_analytics_breed"},
        {"keys": [("recognized", 1)], "name": "idx_analytics_recognized"},
        {"keys": [("timestamp", -1)], "name": "idx_analytics_timestamp"},
    ],
}

# ── JSON Schema Validators ─────────────────────────────────────────────

SCHEMA_VALIDATIONS: dict[str, dict[str, Any]] = {
    BREEDS: {
        "validator": {
            "$jsonSchema": {
                "bsonType": "object",
                "required": ["name", "species", "origin", "temperament"],
                "properties": {
                    "name": {"bsonType": "string", "description": "Breed name (model class name)"},
                    "species": {"enum": ["cat", "dog"], "description": "Species label"},
                    "origin": {"bsonType": "string"},
                    "temperament": {"bsonType": "string"},
                    "energy_level": {"enum": ["low", "medium", "high"]},
                    "trainability": {"enum": ["low", "medium", "high"]},
                    "apartment_friendly": {"bsonType": "bool"},
                    "good_with_children": {"bsonType": "bool"},
                    "good_with_other_pets": {"bsonType": "bool"},
                },
            }
        },
        "validationLevel": "moderate",
        "validationAction": "warn",
    },
    MODEL_VERSIONS: {
        "validator": {
            "$jsonSchema": {
                "bsonType": "object",
                "required": ["version", "classes", "is_active"],
                "properties": {
                    "version": {"bsonType": "string"},
                    "classes": {"bsonType": "array", "items": {"bsonType": "string"}},
                    "is_active": {"bsonType": "bool"},
                    "accuracy": {"bsonType": ["number", "null"]},
                    "val_accuracy": {"bsonType": ["number", "null"]},
                    "model_path": {"bsonType": "string"},
                },
            }
        },
        "validationLevel": "moderate",
        "validationAction": "warn",
    },
    DATASET_VERSIONS: {
        "validator": {
            "$jsonSchema": {
                "bsonType": "object",
                "required": ["version", "source", "total_images", "total_breeds"],
                "properties": {
                    "version": {"bsonType": "string"},
                    "source": {"bsonType": "string"},
                    "num_images": {"bsonType": "int"},
                    "total_images": {"bsonType": "int"},
                    "total_breeds": {"bsonType": "int"},
                    "train_split": {"bsonType": ["number", "null"]},
                    "val_split": {"bsonType": ["number", "null"]},
                    "test_split": {"bsonType": ["number", "null"]},
                },
            }
        },
        "validationLevel": "moderate",
        "validationAction": "warn",
    },
}


# ── Reference Document Shapes ──────────────────────────────────────────

@dataclass
class BreedDoc:
    """Shape of a document in the ``breeds`` collection."""

    name: str = ""
    species: str = ""
    origin: str = ""
    country: str = ""
    lifespan: str = ""
    weight: str = ""
    height: str = ""
    coat_type: str = ""
    temperament: str = ""
    energy_level: str = ""
    trainability: str = ""
    exercise_needs: str = ""
    grooming_needs: str = ""
    health_issues: str = ""
    diet: str = ""
    climate_suitability: str = ""
    apartment_friendly: bool = False
    good_with_children: bool = False
    good_with_other_pets: bool = False
    interesting_facts: str = ""
    similar_breeds: list[str] = field(default_factory=list)


@dataclass
class PendingContributionDoc:
    """Shape of a document in the ``pending_contributions`` collection."""

    image_url: str = ""
    suggested_breed: str = ""
    species: str = ""
    confidence: float = 0.0
    top_predictions: list[dict] = field(default_factory=list)
    contributor_ip: str = ""
    status: str = "pending"  # pending | approved | rejected
    notes: str = ""
    reviewed_by: str | None = None
    reviewed_at: str | None = None


@dataclass
class ApprovedContributionDoc:
    """Shape of a document in the ``approved_contributions`` collection."""

    original_contribution_id: str = ""
    image_url: str = ""
    breed: str = ""
    species: str = ""
    verified_by: str = ""
    verified_at: str = ""


@dataclass
class ModelVersionDoc:
    """Shape of a document in the ``model_versions`` collection."""

    version: str = ""
    description: str = ""
    kernel: str = ""
    accuracy: float | None = None
    val_accuracy: float | None = None
    dataset_version: str = ""
    feature_config: dict | None = None
    model_path: str = ""
    model_size_bytes: int | None = None
    classes: list[str] = field(default_factory=list)
    is_active: bool = False
    report: dict | None = None


@dataclass
class DatasetVersionDoc:
    """Shape of a document in the ``dataset_versions`` collection."""

    version: str = ""
    source: str = ""
    num_images: int = 0
    num_breeds: int = 0
    added_images: int = 0
    added_breeds: list[str] = field(default_factory=list)
    total_images: int = 0
    total_breeds: int = 0
    train_split: float = 0.0
    val_split: float = 0.0
    test_split: float = 0.0
    checksum: str = ""
    notes: str = ""


@dataclass
class UserDoc:
    """Shape of a document in the ``users`` collection (future-ready)."""

    email: str = ""
    username: str = ""
    hashed_password: str = ""
    role: str = "user"  # user | admin | reviewer
    is_active: bool = True
