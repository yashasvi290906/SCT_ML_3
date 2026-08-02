"""Tests for the inference engine package.

Uses a tiny deterministic CNN (``TinyCNN``) injected through the
``model=`` override so no checkpoint or GPU is required.  Backend tests
(TorchScript / ONNX) export the same tiny model to temp files.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from app.services.inference import (
    BackendNotAvailable,
    BatchPredictor,
    InferenceCache,
    InferenceConfig,
    InferencePredictor,
    InvalidImage,
    ModelLoader,
    TemperatureScaler,
    UnsupportedFormat,
    benchmark,
    save_benchmark,
)
from app.services.inference.confidence import ConfidenceCalibrator
from app.services.inference.exceptions import CheckpointError
from app.services.inference.preprocessing import (
    PreprocessedImage,
    PreprocessingConfig,
    PreprocessingPipeline,
)

N_CLASSES = 5
SEED = 7


class TinyCNN(nn.Module):
    """Minimal stand-in for the production model (features + classifier)."""

    def __init__(self, n_classes: int = N_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(16, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


@pytest.fixture(scope="module")
def tiny_model() -> nn.Module:
    torch.manual_seed(SEED)
    model = TinyCNN()
    model.eval()
    return model


@pytest.fixture(scope="module")
def config() -> InferenceConfig:
    return InferenceConfig(
        checkpoint_path="unused.pth",
        model_name="tiny_cnn",
        num_classes=N_CLASSES,
        class_names=[f"breed_{i}" for i in range(N_CLASSES)],
    )


@pytest.fixture(scope="module")
def loader(tiny_model, config) -> ModelLoader:
    return ModelLoader(config, model=tiny_model)


@pytest.fixture(scope="module")
def predictor(loader) -> InferencePredictor:
    preprocessing = PreprocessingPipeline(
        PreprocessingConfig(image_size=(64, 64), apply_exif_orientation=False)
    )
    return InferencePredictor(loader=loader, preprocessing=preprocessing)


def _image(size: int = 96) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    return np.stack([
        (x * 255 // max(1, size - 1)).astype(np.uint8),
        (y * 255 // max(1, size - 1)).astype(np.uint8),
        np.full((size, size), 128, dtype=np.uint8),
    ], axis=-1)


def _write_image(path: Path, size: int = 96, fmt: str = "PNG") -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_image(size)).save(path, fmt)
    return path


class TestPreprocessingPipeline:
    def test_from_numpy_shape_dtype(self):
        pipe = PreprocessingPipeline(PreprocessingConfig(image_size=(64, 64)))
        out = pipe.from_numpy(_image())
        assert out.tensor.shape == (3, 64, 64)
        assert out.tensor.dtype == np.float32
        assert np.isfinite(out.tensor).all()
        assert out.original_size == (96, 96)

    def test_from_numpy_grayscale(self):
        pipe = PreprocessingPipeline(PreprocessingConfig(image_size=(64, 64)))
        gray = _image()[:, :, 0]
        out = pipe.from_numpy(gray)
        assert out.tensor.shape == (3, 64, 64)

    def test_from_numpy_rgba(self):
        pipe = PreprocessingPipeline(PreprocessingConfig(image_size=(64, 64)))
        rgba = np.concatenate([_image(), np.full((96, 96, 1), 255, np.uint8)], axis=2)
        out = pipe.from_numpy(rgba)
        assert out.tensor.shape == (3, 64, 64)

    def test_from_numpy_bgr_equals_rgb_flipped(self):
        pipe = PreprocessingPipeline(PreprocessingConfig(image_size=(64, 64)))
        img = _image()
        rgb = pipe.from_numpy(img).tensor
        bgr = pipe.from_numpy(img[:, :, ::-1], color_order="bgr").tensor
        assert np.abs(rgb - bgr).max() == 0.0

    def test_from_path_and_bytes(self, tmp_path):
        pipe = PreprocessingPipeline(PreprocessingConfig(image_size=(64, 64)))
        path = _write_image(tmp_path / "pet.png")
        a = pipe.from_path(path)
        b = pipe.from_bytes(path.read_bytes())
        assert np.abs(a.tensor - b.tensor).max() == 0.0
        assert a.format == "PNG"

    def test_missing_file(self):
        with pytest.raises(InvalidImage):
            PreprocessingPipeline().from_path("does/not/exist.jpg")

    def test_empty_bytes(self):
        with pytest.raises(InvalidImage):
            PreprocessingPipeline().from_bytes(b"")

    def test_corrupt_bytes(self):
        with pytest.raises(InvalidImage):
            PreprocessingPipeline().from_bytes(b"\x00\x01\x02\xff not an image")

    def test_unsupported_format(self, tmp_path):
        jpeg = _write_image(tmp_path / "x.jpg", fmt="JPEG").read_bytes()
        restricted = PreprocessingPipeline(
            PreprocessingConfig(supported_formats=("PNG",))
        )
        with pytest.raises(UnsupportedFormat):
            restricted.from_bytes(jpeg)

    def test_tiny_image_rejected(self):
        pipe = PreprocessingPipeline()
        with pytest.raises(InvalidImage):
            pipe.from_numpy(np.zeros((16, 16, 3), np.uint8))

    def test_huge_image_rejected(self):
        pipe = PreprocessingPipeline()
        with pytest.raises(InvalidImage):
            pipe.from_numpy(np.zeros((5000, 5000, 3), np.uint8))

    def test_non_uint8_rejected(self):
        pipe = PreprocessingPipeline()
        with pytest.raises(InvalidImage):
            pipe.from_numpy(np.zeros((64, 64, 3), np.float32))

    def test_batch_stacks(self):
        pipe = PreprocessingPipeline(PreprocessingConfig(image_size=(64, 64)))
        items = [pipe.from_numpy(_image()) for _ in range(3)]
        stacked = pipe.batch(items)
        assert stacked.shape == (3, 3, 64, 64)

    def test_preprocessed_batched(self):
        pipe = PreprocessingPipeline(PreprocessingConfig(image_size=(64, 64)))
        out = pipe.from_numpy(_image())
        assert out.batched().shape == (1, 3, 64, 64)


class TestPredictor:
    def test_single_prediction(self, predictor):
        result = predictor.predict(_image())
        assert result.prediction
        assert 0.0 <= result.confidence <= 1.0
        assert len(result.top3) == 3
        assert result.top3[0].rank == 1
        probs = [t.confidence for t in result.top3]
        assert probs == sorted(probs, reverse=True)
        assert result.latency_ms >= 0.0
        assert result.device and result.backend == "pytorch"
        assert result.request_id.startswith("inf-")

    def test_confidence_is_top_probability(self, predictor):
        result = predictor.predict(_image())
        assert abs(result.confidence - result.top3[0].confidence) < 1e-6

    def test_top3_sums_within_one(self, predictor):
        result = predictor.predict(_image(), include_probs=True)
        assert result.probabilities is not None
        assert abs(sum(result.probabilities.values()) - 1.0) < 1e-4

    def test_top_k_parameter(self, predictor):
        result = predictor.predict(_image(), top_k=2)
        assert len(result.top3) == 2

    def test_predict_topk(self, predictor):
        result = predictor.predict_topk(_image(), k=1)
        assert len(result.top3) == 1

    def test_from_bytes_and_path(self, predictor, tmp_path):
        path = _write_image(tmp_path / "x.jpg", fmt="JPEG")
        r1 = predictor.predict_from_path(path)
        r2 = predictor.predict_from_bytes(path.read_bytes())
        assert r1.prediction == r2.prediction

    def test_from_pil(self, predictor, tmp_path):
        from PIL import Image

        path = _write_image(tmp_path / "x.png")
        result = predictor.predict_from_pil(Image.open(path))
        assert result.prediction

    def test_include_breed_info(self, predictor):
        result = predictor.predict(_image(), include_breed_info=True)
        assert result.breed_info is None or result.breed_info.name

    def test_unknown_flag_under_threshold(self, predictor):
        calibrator = ConfidenceCalibrator(unknown_threshold=0.99, warn_threshold=0.999)
        from app.services.inference.predictor import InferencePredictor

        p = InferencePredictor(loader=predictor.loader, calibrator=calibrator,
                               preprocessing=predictor.preprocessing)
        result = p.predict(_image())
        assert result.unknown is True
        assert result.low_confidence is True

    def test_batch_consistent_with_single(self, predictor):
        images = [_image(64), _image(80), _image(96)]
        singles = [predictor.predict(img) for img in images]
        batched = predictor.predict_batch(images)
        assert len(batched) == 3
        for s, b in zip(singles, batched):
            assert s.prediction == b.prediction
            assert abs(s.confidence - b.confidence) < 1e-4

    def test_predict_batch_empty(self, predictor):
        assert predictor.predict_batch([]) == []


class TestBatchPredictor:
    def test_predict_folder(self, predictor, tmp_path):
        for name in ("a.png", "b.jpg", "c.jpg"):
            _write_image(tmp_path / name, size=64)
        batcher = BatchPredictor(predictor, max_workers=2, chunk_size=2)
        batch = batcher.predict_folder(tmp_path, recursive=False, progress=False)
        assert batch.n_ok == 3
        assert batch.n_failed == 0
        assert batch.n_images == 3
        assert all(r.image_path for r in batch.results)

    def test_predict_folder_recursive_and_limit(self, predictor, tmp_path):
        sub = tmp_path / "sub"
        _write_image(tmp_path / "top.png", size=64)
        for i in range(3):
            _write_image(sub / f"x{i}.jpg", size=64)
        batcher = BatchPredictor(predictor, max_workers=2)
        all_ = batcher.predict_folder(tmp_path, recursive=True, progress=False)
        assert all_.n_ok == 4
        limited = batcher.predict_folder(tmp_path, recursive=True, limit=2, progress=False)
        assert limited.n_ok == 2

    def test_predict_folder_missing(self, predictor, tmp_path):
        batcher = BatchPredictor(predictor)
        with pytest.raises(InvalidImage):
            batcher.predict_folder(tmp_path / "nope")

    def test_predict_paths_with_failure(self, predictor, tmp_path):
        good = _write_image(tmp_path / "good.png", size=64)
        bad = tmp_path / "bad.png"
        bad.write_bytes(b"corrupt")
        batcher = BatchPredictor(predictor)
        batch = batcher.predict_paths([good, bad], progress=False)
        assert batch.n_ok == 1
        assert batch.n_failed == 1
        assert batch.errors[0]["path"].endswith("bad.png")

    def test_predict_images(self, predictor):
        batcher = BatchPredictor(predictor, chunk_size=2)
        batch = batcher.predict_images([_image(64)] * 5, progress=False)
        assert batch.n_ok == 5
        assert batch.mean_latency_ms >= 0.0

    def test_export_csv(self, predictor, tmp_path):
        batcher = BatchPredictor(predictor)
        batch = batcher.predict_images([_image(64)] * 2, progress=False)
        out = batcher.export_csv(batch, tmp_path / "out.csv")
        with open(out, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert rows[0][0] == "image"
        assert len(rows) == 3

    def test_export_json(self, predictor, tmp_path):
        batcher = BatchPredictor(predictor)
        batch = batcher.predict_images([_image(64)], progress=False)
        out = batcher.export_json(batch, tmp_path / "out.json")
        body = json.loads(out.read_text(encoding="utf-8"))
        assert body["n_ok"] == 1


class TestModelLoader:
    def test_missing_checkpoint_raises(self):
        loader = ModelLoader(InferenceConfig(checkpoint_path="missing.pth"))
        with pytest.raises(CheckpointError):
            loader.load()

    def test_unknown_backend_raises(self, tiny_model):
        loader = ModelLoader(InferenceConfig(backend="caffe"), model=tiny_model)
        with pytest.raises(BackendNotAvailable):
            loader.load()

    def test_load_and_predict_logits(self, predictor):
        tensor = torch.randn(1, 3, 64, 64)
        logits = predictor.loader.predict_logits(tensor)
        assert logits.shape == (1, N_CLASSES)
        assert np.isfinite(logits).all()

    def test_model_override_skips_checkpoint(self, tiny_model):
        loader = ModelLoader(InferenceConfig(checkpoint_path="unused.pth"), model=tiny_model)
        assert loader.load() is not None

    def test_singleton(self, tiny_model):
        first = ModelLoader.get_instance()
        second = ModelLoader.get_instance()
        assert first is second

    def test_close_and_loaded_flag(self, tiny_model, config):
        loader = ModelLoader(config, model=tiny_model)
        assert not loader.loaded
        loader.load()
        assert loader.loaded
        loader.close()
        assert not loader.loaded

    def test_version_fallback(self, tiny_model, config):
        loader = ModelLoader(config, model=tiny_model)
        assert loader.version


class TestTorchScriptBackend:
    @pytest.fixture(scope="module")
    def scripted(self, tmp_path_factory, tiny_model):
        example = torch.randn(1, 3, 380, 380)
        traced = torch.jit.trace(tiny_model, example)
        path = tmp_path_factory.mktemp("ts") / "model.pt"
        traced.save(str(path))
        return path

    def test_torchscript_prediction_matches(self, scripted, tiny_model):
        ts_loader = ModelLoader(InferenceConfig(
            backend="torchscript", torchscript_path=scripted, model_name="tiny_cnn",
            class_names=[f"breed_{i}" for i in range(N_CLASSES)],
        ))
        torch_loader = ModelLoader(InferenceConfig(
            model_name="tiny_cnn",
            class_names=[f"breed_{i}" for i in range(N_CLASSES)],
        ), model=tiny_model)
        pipe = PreprocessingPipeline(PreprocessingConfig(image_size=(64, 64)))
        a = ts_loader.predict_logits(torch.from_numpy(pipe.from_numpy(_image()).batched()))
        b = torch_loader.predict_logits(torch.from_numpy(pipe.from_numpy(_image()).batched()))
        assert np.abs(a - b).max() < 1e-5


class TestOnnxBackend:
    @pytest.fixture(scope="module")
    def onnx_file(self, tmp_path_factory, tiny_model):
        path = tmp_path_factory.mktemp("onnx") / "model.onnx"
        torch.onnx.export(
            tiny_model,
            torch.randn(1, 3, 380, 380),
            str(path),
            input_names=["input"], output_names=["output"],
            dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"},
                          "output": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        return path

    def test_onnx_prediction_matches(self, onnx_file, tiny_model):
        names = [f"breed_{i}" for i in range(N_CLASSES)]
        onnx_loader = ModelLoader(InferenceConfig(
            backend="onnx", onnx_path=onnx_file, model_name="tiny_cnn",
            class_names=names,
        ))
        torch_loader = ModelLoader(InferenceConfig(
            model_name="tiny_cnn", class_names=names,
        ), model=tiny_model)
        pipe = PreprocessingPipeline(PreprocessingConfig(image_size=(64, 64)))
        x = torch.from_numpy(pipe.from_numpy(_image()).batched())
        a = onnx_loader.predict_logits(x)
        b = torch_loader.predict_logits(x)
        assert np.abs(a - b).max() < 1e-4

    def test_onnx_missing_file_raises(self):
        loader = ModelLoader(InferenceConfig(backend="onnx", onnx_path="nope.onnx"))
        with pytest.raises(CheckpointError):
            loader.load()

    def test_onnx_wrong_extension_raises(self, tmp_path):
        f = tmp_path / "model.bin"
        f.write_bytes(b"x")
        loader = ModelLoader(InferenceConfig(backend="onnx", onnx_path=f))
        with pytest.raises(CheckpointError):
            loader.load()


class TestConfidence:
    def test_identity_calibrator(self):
        cal = ConfidenceCalibrator()
        logits = np.array([[1.0, 2.0, 3.0]])
        out = cal.calibrate(logits[0])
        assert abs(out.probs.sum() - 1.0) < 1e-6
        assert np.argmax(out.probs) == 2

    def test_temperature_scaler_fit_and_argmax_stable(self):
        rng = np.random.default_rng(0)
        logits = rng.normal(0.0, 2.0, size=(200, 5))
        labels = rng.integers(0, 5, size=200)
        temperature = TemperatureScaler.fit_from_logits(logits, labels)
        scaled = TemperatureScaler.apply(logits, temperature)
        assert temperature > 0.0
        assert (np.argmax(scaled, axis=1) == np.argmax(logits, axis=1)).all()

    def test_temperature_scales_confidence(self):
        rng = np.random.default_rng(1)
        logits = rng.normal(0.0, 3.0, size=(50, 5))
        labels = rng.integers(0, 5, size=50)
        temperature = TemperatureScaler.fit_from_logits(logits, labels)
        assert 1e-3 <= temperature <= 10.0

    def test_calibrator_thresholds(self):
        cal = ConfidenceCalibrator(unknown_threshold=0.5, warn_threshold=0.8)
        assert cal.unknown_threshold == 0.5
        assert cal.warn_threshold == 0.8

    def test_calibrate_probs_approximation(self):
        cal = ConfidenceCalibrator(temperature=1.5)
        probs = np.array([0.1, 0.3, 0.6])
        out = cal.calibrate_probs(probs)
        assert abs(out.probs.sum() - 1.0) < 1e-6
        assert np.argmax(out.probs) == 2


class TestCache:
    def test_get_or_set_caches(self):
        cache = InferenceCache()
        calls = []
        def load():
            calls.append(1)
            return "v"
        assert cache.get_or_set("k", load) == "v"
        assert cache.get_or_set("k", load) == "v"
        assert len(calls) == 1

    def test_ttl_expiry(self):
        cache = InferenceCache()
        cache.set("k", "v", ttl_seconds=0.01)
        import time
        time.sleep(0.02)
        assert cache.get("k") is None

    def test_clear(self):
        cache = InferenceCache()
        cache.set("a", 1)
        cache.clear()
        assert cache.get("a") is None


class TestBenchmark:
    def test_benchmark_runs(self, predictor):
        images = [_image(64), _image(64)]
        result = benchmark(predictor, images, iterations=2, warmup=1)
        assert result.image_count == 2
        assert result.iterations == 2
        for stage in ("preprocess", "inference", "postprocess", "total"):
            assert stage in result.timings
            assert result.timings[stage]["mean_ms"] >= 0.0
        assert result.memory["rss_mb"] > 0

    def test_benchmark_empty_images_raises(self, predictor):
        with pytest.raises(ValueError):
            benchmark(predictor, [], iterations=1)

    def test_save_benchmark(self, predictor, tmp_path):
        result = benchmark(predictor, [_image(64)], iterations=1)
        out = save_benchmark(result, tmp_path / "b.json")
        body = json.loads(out.read_text(encoding="utf-8"))
        assert body["backend"] == "pytorch"


class TestPredictionServiceFacade:
    def test_unloaded_service_returns_unknown(self):
        from app.services.prediction import PredictionService

        svc = PredictionService(checkpoint_path="missing_checkpoint.pth")
        assert not svc._loaded
        result = svc.predict(np.zeros((64, 64, 3), np.uint8))
        assert result.breed == "unknown"

    def test_validate_image_messages(self):
        from app.services.prediction import PredictionService

        svc = PredictionService(checkpoint_path="missing_checkpoint.pth")
        assert "None" in svc.validate_image(None)
        assert "numpy" in svc.validate_image("not-an-array")
        assert svc.validate_image(np.zeros((16, 16, 3), np.uint8)) is not None
        assert svc.validate_image(np.zeros((64, 64, 3), np.uint8)) is None
