"""Coverage tests for service-layer modules.

Targets modules with previously low coverage: duplicate checking,
analytics recording, dataset versioning, Cloudinary uploads, inference
postprocessing, and the shared image preprocessing pipeline.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from app.preprocessing import (
    build_pipeline,
    equalize_histogram,
    normalize,
    reduce_noise,
    resize_with_pad,
    to_grayscale,
)
from app.services import analytics as analytics_mod
from app.services.analytics import AnalyticsRecorder
from app.services.cloudinary import CloudinaryError, CloudinaryService
from app.services.dataset_version import DatasetVersionService
from app.services.duplicate_check import DuplicateCheckService
from app.services.inference.postprocessing import (
    probability_map,
    softmax,
    top_k_predictions,
)


# ── DuplicateCheckService ─────────────────────────────────────────────


class TestDuplicateCheck:
    def test_exact_match_ranked_first(self):
        svc = DuplicateCheckService()
        cands = svc.check("Labrador Retriever", "dog")
        assert cands
        assert cands[0]["breed_name"] == "Labrador Retriever"
        assert cands[0]["name_score"] == 1.0
        assert cands[0]["species_score"] == 1.0

    def test_blank_name_returns_empty(self):
        svc = DuplicateCheckService()
        assert svc.check("   ", "dog") == []

    def test_threshold_filters_low_scores(self):
        svc = DuplicateCheckService()
        cands = svc.check("Zzzz Nonexistent Breed", "dog", threshold=0.99)
        assert cands == []

    def test_substring_similarity(self):
        svc = DuplicateCheckService()
        assert svc._name_similarity("retriever", "golden retriever") == 0.8

    def test_jaccard_word_overlap(self):
        svc = DuplicateCheckService()
        assert svc._name_similarity("labrador retriever", "labrador hound") == pytest.approx(0.4)

    def test_species_mismatch_penalises(self):
        svc = DuplicateCheckService()
        total, name, species, image = svc._score_pair(
            "Labrador Retriever", "cat", {"name": "Abyssinian Cat", "species": "dog"},
        )
        assert species == 0.0
        assert total == pytest.approx(name * 0.6)
        cands = svc.check("Labrador Retriever", "dog")
        assert all(c["species"] == "dog" for c in cands)

    def test_sequence_matcher_fallback(self):
        svc = DuplicateCheckService()
        score = svc._name_similarity("golden", "golde retriever")
        assert 0.0 < score < 1.0


# ── AnalyticsRecorder ─────────────────────────────────────────────────


class TestAnalyticsRecorder:
    def _recorder(self, batch_size=20):
        return AnalyticsRecorder(batch_size=batch_size, flush_interval_seconds=0.01)

    def test_record_prediction_shapes_event(self):
        rec = self._recorder()
        rec.record_prediction("Persian Cat", 0.97, True, 42.3, ["Persian Cat", "Siamese"])
        assert len(rec._buffer) == 1
        ev = rec._buffer[0]
        assert ev["event_type"] == "prediction"
        assert ev["breed"] == "Persian Cat"
        assert ev["confidence"] == 0.97
        assert ev["recognized"] is True
        assert ev["top_breeds"] == ["Persian Cat", "Siamese"]

    def test_record_contribution_shapes_event(self):
        rec = self._recorder()
        rec.record_contribution("image", "Siberian Cat", "cat", 3, "submitted")
        ev = rec._buffer[0]
        assert ev["event_type"] == "contribution"
        assert ev["result"] == "submitted"

    def test_record_breed_search_shapes_event(self):
        rec = self._recorder()
        rec.record_breed_search("retriever", 4)
        ev = rec._buffer[0]
        assert ev["event_type"] == "breed_search"
        assert ev["result_count"] == 4

    @pytest.mark.asyncio
    async def test_batch_size_triggers_auto_flush(self, monkeypatch):
        rec = self._recorder(batch_size=2)
        flushed = []

        class _FakeColl:
            async def insert_many(self, docs, ordered=False):
                flushed.extend(docs)

        async def _fake_get_db():
            class _DB:
                def __getitem__(self, name):
                    return _FakeColl()

            return _DB()

        monkeypatch.setattr(analytics_mod, "get_database", _fake_get_db)
        rec.record_prediction("A", 0.5, True, 1.0)
        rec.record_prediction("B", 0.5, True, 1.0)
        await rec.flush()
        await rec._flush_task
        assert len(flushed) == 2
        assert rec._buffer == []

    @pytest.mark.asyncio
    async def test_flush_without_db_is_silent(self, monkeypatch):
        rec = self._recorder()
        rec.record_prediction("A", 0.5, True, 1.0)

        async def _raise():
            raise RuntimeError("no db")

        monkeypatch.setattr(analytics_mod, "get_database", _raise)
        await rec.flush()
        assert rec._buffer == []

    @pytest.mark.asyncio
    async def test_interval_triggers_schedule(self):
        rec = self._recorder()
        await asyncio.sleep(0.03)  # let the interval elapse
        rec.record_prediction("A", 0.5, True, 1.0)
        assert rec._flush_task is not None  # interval elapsed -> scheduled


# ── DatasetVersionService ─────────────────────────────────────────────


class _FakeDatasetRepo:
    def __init__(self):
        self.versions: list[dict] = []
        self.added: list[dict] = []

    async def get_latest_version(self):
        return self.versions[-1] if self.versions else None

    async def add_version(self, **doc):
        self.added.append(doc)
        self.versions.append(doc)
        return "fake-id"

    async def list_versions(self, limit=50, skip=0):
        return list(reversed(self.versions))[:limit]


class _StubDB:
    """Minimal subscriptable stand-in so repository init doesn't crash."""

    def __getitem__(self, name):
        return None


class TestDatasetVersionService:
    @pytest.mark.asyncio
    async def test_first_version_seeds_100(self):
        svc = DatasetVersionService(db=_StubDB())
        svc._repo = _FakeDatasetRepo()
        result = await svc.record_approval(breed="Persian Cat", image_count=3)
        assert result["version"] == "1.0.0"
        assert result["total_images"] > 0

    @pytest.mark.asyncio
    async def test_new_breed_bumps_major(self):
        svc = DatasetVersionService(db=_StubDB())
        repo = _FakeDatasetRepo()
        repo.versions.append({"version": "1.2.3", "total_images": 10, "total_breeds": 5})
        svc._repo = repo
        await svc.record_approval(breed="New Breed", image_count=1, is_new_breed=True)
        assert repo.versions[-1]["version"] == "2.0.0"
        assert repo.versions[-1]["total_breeds"] == 6
        assert repo.versions[-1]["added_breeds"] == ["New Breed"]

    @pytest.mark.asyncio
    async def test_new_images_bump_minor(self):
        svc = DatasetVersionService(db=_StubDB())
        repo = _FakeDatasetRepo()
        repo.versions.append({"version": "1.2.3", "total_images": 10, "total_breeds": 5})
        svc._repo = repo
        await svc.record_approval(breed="Persian Cat", image_count=2)
        assert repo.versions[-1]["version"] == "1.3.0"
        assert repo.versions[-1]["total_images"] == 12

    @pytest.mark.asyncio
    async def test_get_current_and_history(self):
        svc = DatasetVersionService(db=_StubDB())
        repo = _FakeDatasetRepo()
        repo.versions.append({"version": "1.0.0"})
        svc._repo = repo
        assert (await svc.get_current_version())["version"] == "1.0.0"
        assert await svc.get_version_history(limit=1) == [{"version": "1.0.0"}]

    def test_bump_version_logic(self):
        assert DatasetVersionService._bump_version("1.2.3", is_new_breed=True) == "2.0.0"
        assert DatasetVersionService._bump_version("1.2.3", is_new_breed=False) == "1.3.0"


# ── CloudinaryService ─────────────────────────────────────────────────


class TestCloudinary:
    @pytest.mark.asyncio
    async def test_not_configured_returns_none(self, monkeypatch):
        monkeypatch.setattr("app.services.cloudinary.settings.CLOUDINARY_CLOUD_NAME", None)
        monkeypatch.setattr("app.services.cloudinary.settings.CLOUDINARY_API_KEY", None)
        monkeypatch.setattr("app.services.cloudinary.settings.CLOUDINARY_API_SECRET", None)
        svc = CloudinaryService()
        svc._available = None
        assert await svc.upload(b"bytes", "img1") is None
        assert svc.is_configured is False

    @pytest.mark.asyncio
    async def test_delete_not_configured_returns_false(self, monkeypatch):
        monkeypatch.setattr("app.services.cloudinary.settings.CLOUDINARY_CLOUD_NAME", None)
        svc = CloudinaryService()
        svc._available = False
        assert await svc.delete("img1") is False

    @pytest.mark.asyncio
    async def test_upload_success_returns_url(self, monkeypatch):
        class _FakeUploader:
            def upload(self, *args, **kwargs):
                return {"secure_url": "https://res.cloudinary.com/x.jpg"}

        svc = CloudinaryService()
        svc._available = True
        svc._uploader = _FakeUploader()
        url = await svc.upload(b"jpeg-bytes", "img1", folder="contributions")
        assert url == "https://res.cloudinary.com/x.jpg"

    @pytest.mark.asyncio
    async def test_upload_failure_raises(self, monkeypatch):
        class _BoomUploader:
            def upload(self, *args, **kwargs):
                raise RuntimeError("boom")

        svc = CloudinaryService()
        svc._available = True
        svc._uploader = _BoomUploader()
        with pytest.raises(CloudinaryError):
            await svc.upload(b"bytes", "img1")

    @pytest.mark.asyncio
    async def test_delete_success_and_failure(self):
        class _FakeUploader:
            def destroy(self, public_id):
                return {"result": "ok"}

        svc = CloudinaryService()
        svc._available = True
        svc._uploader = _FakeUploader()
        assert await svc.delete("img1") is True

        class _BoomUploader:
            def destroy(self, public_id):
                raise RuntimeError("boom")

        svc._uploader = _BoomUploader()
        assert await svc.delete("img1") is False


# ── Inference postprocessing ──────────────────────────────────────────


class TestPostprocessing:
    def test_softmax_sums_to_one(self):
        probs = softmax(np.array([1.0, 2.0, 3.0]))
        assert probs.shape == (3,)
        assert probs.sum() == pytest.approx(1.0)

    def test_softmax_numerically_stable(self):
        probs = softmax(np.array([1000.0, 1000.0, 1001.0]))
        assert probs.sum() == pytest.approx(1.0)
        assert np.isfinite(probs).all()

    def test_top_k_ordering(self):
        names = ["a", "b", "c"]
        probs = np.array([0.2, 0.5, 0.3])
        top = top_k_predictions(probs, names, k=2)
        assert [t.breed for t in top] == ["b", "c"]
        assert top[0].rank == 1

    def test_top_k_clamps_k(self):
        names = ["a", "b"]
        top = top_k_predictions(np.array([0.1, 0.9]), names, k=99)
        assert len(top) == 2

    def test_top_k_wrong_dimension_raises(self):
        with pytest.raises(Exception):
            top_k_predictions(np.ones((2, 2)), ["a", "b"], k=1)

    def test_top_k_length_mismatch_raises(self):
        with pytest.raises(Exception):
            top_k_predictions(np.ones(3), ["a", "b"], k=1)

    def test_probability_map(self):
        pm = probability_map(np.array([0.1, 0.9]), ["a", "b"])
        assert pm == {"a": 0.1, "b": 0.9}


# ── Shared preprocessing pipeline ─────────────────────────────────────


def _rgb_image(w=64, h=48):
    rng = np.random.default_rng(7)
    return (rng.random((h, w, 3), dtype=np.float32) * 255).astype(np.uint8)


class TestPreprocessing:
    def test_resize_with_pad_exact_size(self):
        out = resize_with_pad(_rgb_image(64, 48), (32, 32))
        assert out.shape == (32, 32, 3)

    def test_resize_with_pad_grayscale_input(self):
        out = resize_with_pad(np.zeros((10, 10), dtype=np.uint8), (8, 8))
        assert out.shape == (8, 8, 3)

    def test_resize_with_pad_rgba_input(self):
        out = resize_with_pad(np.zeros((10, 10, 4), dtype=np.uint8), (8, 8))
        assert out.shape == (8, 8, 3)

    def test_to_grayscale_output_channels(self):
        out = to_grayscale(_rgb_image())
        assert out.ndim == 3 and out.shape[2] == 3

    def test_normalize_applies_mean_std(self):
        img = np.full((4, 4, 3), 127, dtype=np.uint8)
        out = normalize(img)
        assert out.dtype == np.float32
        expected = (127 / 255.0 - 0.485) / 0.229
        assert out[0, 0, 0] == pytest.approx(expected, abs=1e-5)

    def test_equalize_histogram_shape(self):
        out = equalize_histogram(_rgb_image())
        assert out.shape == (48, 64, 3)

    def test_reduce_noise_shape(self):
        out = reduce_noise(_rgb_image(), strength=5)
        assert out.shape == (48, 64, 3)

    def test_pipeline_runs_all_steps(self):
        pipe = build_pipeline(
            target_size=(32, 32),
            use_grayscale=True,
            use_hist_equal=True,
            denoise_strength=5,
        )
        out = pipe(_rgb_image())
        assert out.shape == (32, 32, 3)

    def test_pipeline_steps_built_once(self):
        pipe = build_pipeline(target_size=(16, 16))
        first = pipe.build()
        second = pipe.build()
        assert first is second
