"""Tests for the production inference engine in ``ml.pytorch.inference``.

A deterministic 5-class dummy backend replaces the real checkpoint so
tests run fast on CPU and never touch the trained artifacts. The dummy
model is a zero-weight linear head, so predictions depend only on the
bias vector stored in the checkpoint (or its EMA shadow).
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from ml.pytorch.inference import (
    BackendInfo,
    CheckpointNotFoundError,
    CorruptedCheckpointError,
    CorruptedImageError,
    EnsembleBackend,
    ImageNotFoundError,
    ImageTooLargeError,
    ImageTooSmallError,
    InferenceConfig,
    InferenceError,
    InvalidImageError,
    ModelManager,
    PredictionResult,
    PyTorchInference,
    SoftmaxPostprocessor,
    UnsupportedFormatError,
    ValidationTransformPreprocessor,
    predict,
)

N_CLASSES = 5
INPUT_DIM = 3 * 380 * 380
CLASS_NAMES = [
    "Abyssinian Cat",
    "American Bulldog",
    "Basset Hound",
    "Beagle",
    "Siamese Cat",
]
RAW_BIAS = [0.0, 0.0, 5.0, 0.0, 0.0]          # always predicts index 2
EMA_BIAS = [0.0, 0.0, 0.0, 0.0, 5.0]          # always predicts index 4


class _DummyModel(nn.Module):
    """Zero-weight linear head with parameters named ``weight``/``bias``."""

    def __init__(self, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(out_features, INPUT_DIM))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x.flatten(1), self.weight, self.bias)


class DummyBackend:
    """Deterministic stand-in backend reading the test checkpoint."""

    name = "dummy"
    load_count = 0
    forward_count = 0

    def __init__(self, cfg: InferenceConfig, device: torch.device) -> None:
        self._cfg = cfg
        self.device = device
        self._model: nn.Module | None = None

    def load(self) -> BackendInfo:
        DummyBackend.load_count += 1
        path = Path(self._cfg.checkpoint_path)
        if not path.exists():
            raise CheckpointNotFoundError(f"Checkpoint not found: {path}")
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise CorruptedCheckpointError(f"Could not read checkpoint {path}: {exc}") from exc
        state = checkpoint.get("model_state_dict")
        if state is None:
            raise CorruptedCheckpointError(f"Checkpoint {path} is missing 'model_state_dict'")
        model = _DummyModel(state["bias"].shape[0])
        use_ema = self._cfg.use_ema and bool(checkpoint.get("ema"))
        try:
            model.load_state_dict(checkpoint["ema"]["shadow"] if use_ema else state, strict=True)
        except Exception as exc:
            raise CorruptedCheckpointError(f"Dummy state mismatch: {exc}") from exc
        model.eval()
        self._model = model
        tcfg = checkpoint.get("config") or {}
        return BackendInfo(
            model_name=tcfg.get("model_name", "dummy"),
            num_classes=int(tcfg.get("num_classes", N_CLASSES)),
            checkpoint_epoch=checkpoint.get("epoch"),
            checkpoint_stage=checkpoint.get("stage"),
            best_val_acc=checkpoint.get("best_val_acc"),
            val_acc=checkpoint.get("val_acc"),
            training_config=tcfg,
            ema_weights=use_ema,
            backend=self.name,
        )

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        DummyBackend.forward_count += 1
        with torch.no_grad():
            return self._model(batch)

    def close(self) -> None:
        self._model = None


def _write_checkpoint(
    tmp_path: Path,
    *,
    raw_bias: list[float] | None = None,
    ema_bias: list[float] | None = None,
    include_ema: bool = True,
    num_classes: int = N_CLASSES,
    epoch: int = 37,
    stage: int = 2,
    best: float = 0.9519,
    suffix: str = "model",
    **kwargs,
) -> Path:
    path = tmp_path / f"{suffix}.pth"
    if kwargs.get("corrupt"):
        path.write_bytes(b"not a torch checkpoint at all")
        return path
    state = {
        "weight": torch.zeros(num_classes, INPUT_DIM),
        "bias": torch.tensor(raw_bias or [0.0] * num_classes, dtype=torch.float32),
    }
    payload: dict = {
        "epoch": epoch,
        "stage": stage,
        "model_state_dict": state,
        "best_val_acc": best,
        "val_acc": 0.9501,
        "config": {"model_name": "efficientnet_b0", "num_classes": num_classes, "image_size": (380, 380)},
    }
    if include_ema:
        payload["ema"] = {
            "decay": 0.999,
            "shadow": {
                "weight": torch.zeros(num_classes, INPUT_DIM),
                "bias": torch.tensor(ema_bias or [0.0] * num_classes, dtype=torch.float32),
            },
        }
    torch.save(payload, path)
    return path


def _write_support_files(tmp_path: Path) -> None:
    (tmp_path / "classes.json").write_text(json.dumps({"breeds": CLASS_NAMES}))
    (tmp_path / "metadata.json").write_text(
        json.dumps({"training_completed": "2026-08-01T00:13:05+00:00", "version": "2.0.0"})
    )


def _make_cfg(tmp_path: Path, checkpoint: Path, **overrides) -> InferenceConfig:
    _write_support_files(tmp_path)
    defaults = dict(
        checkpoint_path=checkpoint,
        class_names_path=tmp_path / "classes.json",
        metadata_path=tmp_path / "metadata.json",
        device="cpu",
        warmup=False,
        backend_factory=lambda cfg, dev: DummyBackend(cfg, dev),
    )
    defaults.update(overrides)
    return InferenceConfig(**defaults)


@pytest.fixture(autouse=True)
def _clean_state():
    ModelManager.close_all()
    DummyBackend.load_count = 0
    DummyBackend.forward_count = 0
    yield
    ModelManager.close_all()


@pytest.fixture()
def checkpoint(tmp_path: Path) -> Path:
    return _write_checkpoint(tmp_path, raw_bias=RAW_BIAS, ema_bias=EMA_BIAS)


def _png_bytes(size: tuple[int, int] = (400, 300)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 120, 40)).save(buffer, format="PNG")
    return buffer.getvalue()


def _expected_confidence(bias: list[float], index: int) -> float:
    logits = torch.tensor(bias, dtype=torch.float32)
    return float(torch.softmax(logits, dim=0)[index].item() * 100.0)


# ---------------------------------------------------------------------------
# Singleton & loading
# ---------------------------------------------------------------------------

def test_singleton_is_shared(tmp_path: Path, checkpoint: Path) -> None:
    cfg = _make_cfg(tmp_path, checkpoint)
    first = ModelManager.get_instance(cfg)
    second = ModelManager.get_instance()
    assert first is second
    assert first.load() is first


def test_model_loaded_exactly_once(tmp_path: Path, checkpoint: Path) -> None:
    manager = ModelManager(_make_cfg(tmp_path, checkpoint))
    manager.load()
    manager.load()
    assert DummyBackend.load_count == 1
    assert manager.is_loaded
    assert manager.class_names == CLASS_NAMES


def test_metadata_derived_from_checkpoint(tmp_path: Path, checkpoint: Path) -> None:
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    meta = manager.metadata
    assert meta is not None
    assert meta.checkpoint_epoch == 37
    assert meta.checkpoint_stage == 2
    assert meta.best_val_acc == pytest.approx(0.9519)
    assert meta.model_version == "2.0.0"
    assert meta.training_timestamp == "2026-08-01T00:13:05+00:00"
    assert meta.device == "cpu"
    assert meta.ema_weights is True
    assert meta.image_size == (380, 380)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def test_predict_returns_rich_result(tmp_path: Path, checkpoint: Path) -> None:
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    result = manager.predict(_png_bytes())

    assert isinstance(result, PredictionResult)
    assert result.predicted_class == CLASS_NAMES[4]
    assert result.confidence == pytest.approx(_expected_confidence(EMA_BIAS, 4), abs=0.01)
    assert result.recognized is True
    assert len(result.top5_predictions) == 5
    assert result.top5_predictions[0].rank == 1
    assert result.top5_predictions[0].class_name == CLASS_NAMES[4]
    assert sum(result.probabilities.values()) == pytest.approx(100.0, abs=0.5)
    assert len(result.probabilities) == N_CLASSES
    assert result.inference_time == result.timing.total_ms
    assert result.timing.preprocess_ms >= 0.0
    assert result.timing.inference_ms >= 0.0
    assert result.timing.postprocess_ms >= 0.0
    assert result.timing.total_ms > 0.0
    assert result.request_id
    assert result.model_name == "efficientnet_b0"
    assert result.image_size == (380, 380)
    assert result.device == "cpu"


def test_predict_accepts_all_input_sources(tmp_path: Path, checkpoint: Path) -> None:
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    image = Image.open(io.BytesIO(_png_bytes()))
    sources = [
        _png_bytes(),
        image,
        np.asarray(image, dtype=np.uint8),
        np.asarray(image.convert("L"), dtype=np.uint8),
        np.asarray(image.convert("RGBA"), dtype=np.uint8),
    ]
    for source in sources:
        result = manager.predict(source)
        assert result.predicted_class == CLASS_NAMES[4]
        assert result.confidence == pytest.approx(_expected_confidence(EMA_BIAS, 4), abs=0.01)


def test_predict_accepts_file_path(tmp_path: Path, checkpoint: Path) -> None:
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    path = tmp_path / "photo.png"
    path.write_bytes(_png_bytes())
    result = manager.predict(str(path))
    assert result.predicted_class == CLASS_NAMES[4]


def test_raw_weights_when_ema_disabled(tmp_path: Path, checkpoint: Path) -> None:
    manager = ModelManager(_make_cfg(tmp_path, checkpoint, use_ema=False)).load()
    result = manager.predict(_png_bytes())
    assert result.predicted_class == CLASS_NAMES[2]
    assert manager.metadata.ema_weights is False


def test_fallback_to_raw_when_ema_shadow_missing(tmp_path: Path) -> None:
    checkpoint = _write_checkpoint(tmp_path, raw_bias=RAW_BIAS, ema_bias=None, include_ema=False)
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    result = manager.predict(_png_bytes())
    assert result.predicted_class == CLASS_NAMES[2]
    assert manager.metadata.ema_weights is False


def test_top_k_capped_by_num_classes(tmp_path: Path, checkpoint: Path) -> None:
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    result = manager.predict(_png_bytes(), top_k=10)
    assert len(result.top5_predictions) == N_CLASSES


def test_recognized_threshold(tmp_path: Path, checkpoint: Path) -> None:
    manager = ModelManager(
        _make_cfg(tmp_path, checkpoint, recognized_threshold_pct=99.9)
    ).load()
    assert manager.predict(_png_bytes()).recognized is False


def test_request_ids_are_unique(tmp_path: Path, checkpoint: Path) -> None:
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    assert manager.predict(_png_bytes()).request_id != manager.predict(_png_bytes()).request_id


def test_batch_matches_single_predictions(tmp_path: Path, checkpoint: Path) -> None:
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    image_a = _png_bytes()
    image_b = Image.open(io.BytesIO(_png_bytes(size=(320, 240))))
    batch = manager.predict_batch([image_a, image_b])
    assert len(batch) == 2
    for result, image in zip(batch, [image_a, image_b]):
        single = manager.predict(image)
        assert result.predicted_class == single.predicted_class
        assert result.confidence == single.confidence


def test_empty_batch_returns_empty(tmp_path: Path, checkpoint: Path) -> None:
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    assert manager.predict_batch([]) == []


def test_predict_logits_for_gradcam(tmp_path: Path, checkpoint: Path) -> None:
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    tensor = manager.preprocess(_png_bytes())
    logits = manager.predict_logits(tensor.unsqueeze(0))
    assert logits.shape == (1, N_CLASSES)


def test_warmup_runs_forward_pass(tmp_path: Path, checkpoint: Path) -> None:
    manager = ModelManager(_make_cfg(tmp_path, checkpoint, warmup=True))
    manager.load()
    assert DummyBackend.forward_count == 1
    manager.warmup()
    assert DummyBackend.forward_count == 1


def test_module_convenience_predict(tmp_path: Path, checkpoint: Path) -> None:
    ModelManager.get_instance(_make_cfg(tmp_path, checkpoint))
    result = predict(_png_bytes())
    assert result.predicted_class == CLASS_NAMES[4]


def test_legacy_facade_contract(tmp_path: Path, checkpoint: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "ml.pytorch.inference._default_backend_factory",
        lambda cfg, dev: DummyBackend(cfg, dev),
    )
    _write_support_files(tmp_path)
    inference = PyTorchInference(
        checkpoint_path=str(checkpoint),
        class_names_path=str(tmp_path / "classes.json"),
    ).load()
    assert inference.loaded
    image = np.zeros((300, 400, 3), dtype=np.uint8)
    breed, probability, top_k = inference.predict(image)
    assert breed == CLASS_NAMES[4]
    assert 0.0 < probability <= 1.0
    assert len(top_k) == 5
    assert top_k[0][0] == CLASS_NAMES[4]
    assert top_k[0][1] == pytest.approx(_expected_confidence(EMA_BIAS, 4) / 100.0, abs=0.001)
    assert inference.predict_top3(image) == (breed, probability, top_k)


# ---------------------------------------------------------------------------
# Input validation errors
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (b"", CorruptedImageError),
        (b"\x89PNG\r\n\x1a\nthis is not a real png", CorruptedImageError),
        (None, UnsupportedFormatError),
        (12345, UnsupportedFormatError),
        (np.zeros((10, 10, 3), dtype=np.float32), InvalidImageError),
        (np.zeros((10, 10, 10, 10, 3), dtype=np.uint8), InvalidImageError),
    ],
)
def test_invalid_inputs_rejected(tmp_path, checkpoint, source, expected) -> None:
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    with pytest.raises(expected):
        manager.predict(source)


def test_unsupported_format_bytes_rejected(tmp_path: Path, checkpoint: Path) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (100, 100), (1, 2, 3)).save(buffer, format="BMP")
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    with pytest.raises(UnsupportedFormatError):
        manager.predict(buffer.getvalue())


def test_unsupported_extension_rejected(tmp_path: Path, checkpoint: Path) -> None:
    path = tmp_path / "photo.gif"
    path.write_bytes(b"GIF89a")
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    with pytest.raises(UnsupportedFormatError):
        manager.predict(str(path))


def test_missing_file_rejected(tmp_path: Path, checkpoint: Path) -> None:
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    with pytest.raises(ImageNotFoundError):
        manager.predict(str(tmp_path / "nope.jpg"))


def test_empty_file_rejected(tmp_path: Path, checkpoint: Path) -> None:
    path = tmp_path / "empty.png"
    path.write_bytes(b"")
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    with pytest.raises(CorruptedImageError):
        manager.predict(str(path))


def test_corrupt_file_rejected(tmp_path: Path, checkpoint: Path) -> None:
    path = tmp_path / "broken.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x00")
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    with pytest.raises(CorruptedImageError):
        manager.predict(str(path))


def test_tiny_image_rejected(tmp_path: Path, checkpoint: Path) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buffer, format="PNG")
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    with pytest.raises(ImageTooSmallError):
        manager.predict(buffer.getvalue())


def test_huge_image_rejected(tmp_path: Path, checkpoint: Path) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (5000, 4000)).save(buffer, format="PNG")
    manager = ModelManager(_make_cfg(tmp_path, checkpoint)).load()
    with pytest.raises(ImageTooLargeError):
        manager.predict(buffer.getvalue())


# ---------------------------------------------------------------------------
# Checkpoint errors
# ---------------------------------------------------------------------------

def test_missing_checkpoint_raises(tmp_path: Path) -> None:
    checkpoint = tmp_path / "missing.pth"
    manager = ModelManager(_make_cfg(tmp_path, checkpoint))
    with pytest.raises(CheckpointNotFoundError):
        manager.load()


def test_corrupted_checkpoint_raises(tmp_path: Path) -> None:
    checkpoint = _write_checkpoint(tmp_path, corrupt=True)
    manager = ModelManager(_make_cfg(tmp_path, checkpoint))
    with pytest.raises(CorruptedCheckpointError):
        manager.load()


def test_checkpoint_without_state_dict_raises(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pth"
    torch.save({"epoch": 1}, checkpoint)
    manager = ModelManager(_make_cfg(tmp_path, checkpoint))
    with pytest.raises(CorruptedCheckpointError):
        manager.load()


def test_shape_mismatch_raises(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pth"
    torch.save(
        {"model_state_dict": {"weight": torch.zeros(2, 4), "bias": torch.zeros(2)}},
        checkpoint,
    )
    manager = ModelManager(_make_cfg(tmp_path, checkpoint))
    with pytest.raises(CorruptedCheckpointError):
        manager.load()


# ---------------------------------------------------------------------------
# Versioned models (A/B) and ensembles
# ---------------------------------------------------------------------------

def test_versioned_predictions_ab(tmp_path: Path, checkpoint: Path) -> None:
    cfg_a = _make_cfg(tmp_path, checkpoint)
    cfg_b = _make_cfg(tmp_path, checkpoint, use_ema=False)
    ModelManager.register_version("raw-v2", cfg_b)
    manager = ModelManager(cfg_a).load()
    assert manager.predict(_png_bytes()).predicted_class == CLASS_NAMES[4]
    assert manager.predict(_png_bytes(), version="raw-v2").predicted_class == CLASS_NAMES[2]
    with pytest.raises(InferenceError):
        manager.predict(_png_bytes(), version="nope")


def test_duplicate_version_rejected(tmp_path: Path, checkpoint: Path) -> None:
    cfg = _make_cfg(tmp_path, checkpoint)
    ModelManager.register_version("v1", cfg)
    with pytest.raises(InferenceError):
        ModelManager.register_version("v1", cfg)


def test_ensemble_backend_averages(tmp_path: Path) -> None:
    checkpoint_a = _write_checkpoint(tmp_path, raw_bias=[0.0, 0.0, 8.0, 0.0, 0.0], include_ema=False)
    checkpoint_b = _write_checkpoint(
        tmp_path,
        raw_bias=[0.0, 0.0, 0.0, 3.0, 4.0],
        include_ema=False,
        suffix="model_b",
    )
    cfg_a = _make_cfg(tmp_path, checkpoint_a, use_ema=False)
    cfg_b = _make_cfg(tmp_path, checkpoint_b, use_ema=False)

    def ensemble_factory(cfg, device):
        return EnsembleBackend(cfg, device, [DummyBackend(cfg_a, device), DummyBackend(cfg_b, device)])

    manager = ModelManager(_make_cfg(tmp_path, checkpoint_a, backend_factory=ensemble_factory)).load()
    result = manager.predict(_png_bytes())
    assert manager.metadata.backend == "ensemble"
    assert result.predicted_class == CLASS_NAMES[2]
    assert result.confidence < 60.0
    assert manager.predict_logits(manager.preprocess(_png_bytes()).unsqueeze(0)).shape == (1, N_CLASSES)


# ---------------------------------------------------------------------------
# Standalone components
# ---------------------------------------------------------------------------

def test_validation_preprocessor_matches_training_transform() -> None:
    preprocessor = ValidationTransformPreprocessor()
    assert preprocessor.input_size == (380, 380)
    image = Image.new("RGB", (800, 600), (100, 150, 200))
    tensor = preprocessor.preprocess(image)
    assert tensor.shape == (3, 380, 380)
    assert tensor.dtype == torch.float32
    pixels = np.array([100, 150, 200], dtype=np.float32) / 255.0
    means = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    stds = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    assert float(tensor.mean()) == pytest.approx(float(np.mean((pixels - means) / stds)), abs=1e-4)


def test_softmax_postprocessor_outputs_probabilities() -> None:
    postprocessor = SoftmaxPostprocessor()
    probs = postprocessor.postprocess(torch.tensor([[1.0, 2.0, 3.0]]))
    assert probs.shape == (1, 3)
    assert np.isclose(probs.sum(), 1.0)
    assert probs[0].argmax() == 2
