"""Database seeding tests.

These run against mongomock-motor, so no real MongoDB is required:
``DatabaseManager`` is pointed at an in-memory client via monkeypatching
``AsyncIOMotorClient`` in :mod:`app.database.connection`.
"""

import pytest
from fastapi.testclient import TestClient
from mongomock_motor import AsyncMongoMockClient

import app.database.connection as conn_mod
from app.database import db_manager
from app.database.collections import (
    BREEDS,
    DATASET_VERSIONS,
    MODEL_VERSIONS,
    PENDING_CONTRIBUTIONS,
    APPROVED_CONTRIBUTIONS,
    USERS,
    ANALYTICS_EVENTS,
)
from app.database.repositories.breeds import BreedRepository
from app.database.repositories.datasets import DatasetVersionRepository
from app.database.repositories.models import ModelVersionRepository
from app.database.seed import (
    build_breed_seed_docs,
    build_dataset_seed_docs,
    build_model_seed_docs,
    initialize_database,
    load_model_class_names,
    reseed_database,
)
from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
async def mock_mongo(monkeypatch):
    """Connect ``db_manager`` to an in-memory mongomock instance."""
    monkeypatch.setattr(conn_mod, "AsyncIOMotorClient", AsyncMongoMockClient)
    await db_manager.connect("mongodb://localhost:27017", "petinsight_seed_test")
    yield
    await db_manager.close()


def _breed_repo():
    return BreedRepository(db_manager.db)


def _model_repo():
    return ModelVersionRepository(db_manager.db)


def _dataset_repo():
    return DatasetVersionRepository(db_manager.db)


class TestSeedBuilders:
    def test_breed_docs_cover_exactly_the_model_classes(self):
        names = {doc["name"] for doc in build_breed_seed_docs()}
        assert len(names) == 37
        assert names == set(load_model_class_names())

    def test_breed_docs_contain_meaningful_values(self):
        for doc in build_breed_seed_docs():
            assert doc["species"] in ("cat", "dog")
            assert doc["origin"].strip()
            assert doc["temperament"].strip()
            assert doc["interesting_facts"].strip()
            assert doc["energy_level"] in ("low", "medium", "high")
            assert doc["trainability"] in ("low", "medium", "high")
            assert isinstance(doc["apartment_friendly"], bool)

    def test_model_seed_doc_reflects_deployed_checkpoint(self):
        (doc,) = build_model_seed_docs()
        assert doc["version"] == "1.0.0"
        assert doc["is_active"] is True
        assert len(doc["classes"]) == 37
        assert doc["accuracy"] == 0.9519
        assert doc["model_path"].endswith("best_model.pth")
        assert doc["feature_config"]["model_name"] == "efficientnet_b0"

    def test_dataset_seed_doc_reflects_statistics(self):
        (doc,) = build_dataset_seed_docs()
        assert doc["version"] == "1.0.0"
        assert doc["num_images"] == 7349
        assert doc["num_breeds"] == 37
        assert round(doc["train_split"] + doc["val_split"] + doc["test_split"], 2) == 1.0
        assert doc["source"] == "Oxford-IIIT Pet Dataset"


class TestInitializeDatabase:
    async def test_seeds_fresh_database(self):
        counts = await initialize_database(db_manager.db)
        assert counts == {
            BREEDS: 37,
            MODEL_VERSIONS: 1,
            DATASET_VERSIONS: 1,
        }
        assert await _breed_repo().count() == 37
        model = await _model_repo().get_version("1.0.0")
        assert model is not None
        assert (await _model_repo().get_active_model()) is not None
        assert await _dataset_repo().get_latest_version() is not None

    async def test_is_idempotent_on_second_run(self):
        first = await initialize_database(db_manager.db)
        second = await initialize_database(db_manager.db)
        assert first == second == {
            BREEDS: 37,
            MODEL_VERSIONS: 1,
            DATASET_VERSIONS: 1,
        }
        assert await _breed_repo().count() == 37
        assert await _model_repo().count() == 1
        assert await _dataset_repo().count() == 1

    async def test_skips_when_not_connected(self):
        await db_manager.close()
        assert await initialize_database() == {}
        assert db_manager.is_connected is False

    async def test_recreates_dropped_collection(self):
        await initialize_database(db_manager.db)
        await db_manager.db.drop_collection(BREEDS)
        await initialize_database(db_manager.db)
        assert await _breed_repo().count() == 37

    async def test_indexes_are_created(self):
        await initialize_database(db_manager.db)
        breed_indexes = await db_manager.db[BREEDS].index_information()
        assert breed_indexes["idx_breed_name"]["unique"] is True
        model_indexes = await db_manager.db[MODEL_VERSIONS].index_information()
        assert model_indexes["idx_version"]["unique"] is True
        ds_indexes = await db_manager.db[DATASET_VERSIONS].index_information()
        assert "idx_version" in ds_indexes

    async def test_seeded_breeds_have_unique_names(self):
        await initialize_database(db_manager.db)
        docs = await _breed_repo().find_many(projection={"name": 1})
        names = [d["name"] for d in docs]
        assert len(names) == len(set(names)) == 37


class TestReseedDatabase:
    async def test_reseed_rebuilds_seed_collections(self):
        await initialize_database(db_manager.db)
        await db_manager.db[BREEDS].insert_one({"name": "Fake Breed", "species": "dog"})
        await db_manager.db[MODEL_VERSIONS].insert_one({"version": "9.9.9"})
        assert await _breed_repo().count() == 38
        assert await _model_repo().count() == 2

        counts = await reseed_database(db_manager.db)
        assert counts == {
            BREEDS: 37,
            MODEL_VERSIONS: 1,
            DATASET_VERSIONS: 1,
        }
        assert await _breed_repo().find_one({"name": "Fake Breed"}) is None
        assert await _model_repo().get_version("9.9.9") is None


class TestStatusEndpoint:
    async def test_status_reports_seeded_state(self):
        await initialize_database(db_manager.db)
        resp = client.get("/api/v1/admin/database/status")
        assert resp.status_code == 200
        body = resp.json()
        assert set(body["collections"]) == {
            BREEDS,
            PENDING_CONTRIBUTIONS,
            APPROVED_CONTRIBUTIONS,
            MODEL_VERSIONS,
            DATASET_VERSIONS,
            USERS,
            ANALYTICS_EVENTS,
        }
        assert body["collections"][BREEDS] == 37
        assert body["collections"][MODEL_VERSIONS] == 1
        assert body["collections"][DATASET_VERSIONS] == 1
        assert body["initialized"] is True
        assert "idx_breed_name" in body["indexes"][BREEDS]


class TestReseedEndpoint:
    def test_reseed_allowed_in_development(self):
        client.post("/api/v1/admin/database/reseed")
        resp = client.post("/api/v1/admin/database/reseed")
        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["collections"][BREEDS] == 37

    def test_reseed_blocked_outside_development(self, monkeypatch):
        import app.core.config as config_mod

        monkeypatch.setattr(config_mod.settings, "ENVIRONMENT", "production")
        resp = client.post("/api/v1/admin/database/reseed")
        assert resp.status_code == 403


class TestStartupLogging:
    async def test_startup_log_lines(self, caplog):
        caplog.set_level("INFO", logger="app.database.seed")
        await initialize_database(db_manager.db)

        joined = "\n".join(r.message for r in caplog.records)
        assert "Checking database..." in joined
        assert "Breeds collection empty" in joined
        assert "Seeding breeds..." in joined
        assert "Inserted 37 breeds" in joined
        assert "Inserted model version" in joined
        assert "Inserted dataset version" in joined
        assert "Indexes created" in joined
        assert "Database ready" in joined

        caplog.clear()
        await initialize_database(db_manager.db)
        joined = "\n".join(r.message for r in caplog.records)
        assert "Database already initialized" in joined
        assert "Database ready" in joined
