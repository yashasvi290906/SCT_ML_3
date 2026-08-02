"""Tests for the explainability module (``ml.pytorch.explainability``).

A tiny seeded CNN stands in for EfficientNet; a lightweight dummy
backend plugs it into ``ModelManager`` exactly like the production
PyTorch backend. Preset CAM strategies make heatmap-dependent behavior
(bbox, focus regions, low confidence, multiple subjects) deterministic.
"""

from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from ml.pytorch.explainability import (
    ExplanationConfig,
    ExplanationEngine,
    ExplanationResult,
    clear_engine,
)
from ml.pytorch.gradcam import (
    CAMExplainer,
    CAMStrategy,
    GradientComputationError,
    create_explainer,
    list_methods,
)
from ml.pytorch.inference import (
    BackendInfo,
    CheckpointNotFoundError,
    CorruptedCheckpointError,
    CorruptedImageError,
    InferenceConfig,
    ModelManager,
    ModelMetadata,
    PredictionResult,
)
from ml.pytorch.utils import (
    UnsupportedArchitectureError,
    VisualizationError,
    coverage_fraction,
    detect_focus_regions,
    detect_multiple_subjects,
    estimate_bbox,
    iou,
    normalize_map,
)
from ml.pytorch.visualization import (
    apply_colormap,
    blend_overlay,
    compose_side_by_side,
    image_bytes,
    list_colormaps,
    render_heatmap,
    save_image,
)

N_CLASSES = 5
CLASS_NAMES = [
    "Abyssinian Cat",
    "American Bulldog",
    "Basset Hound",
    "Beagle",
    "Siamese Cat",
]


# ---------------------------------------------------------------------------
# Test model + backend
# ---------------------------------------------------------------------------

class TinyCNN(nn.Module):
    """Minimal conv network with a detectable final ``Conv2d`` (like B0)."""

    def __init__(self, n_classes: int = N_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(4, 8, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(8, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return self.classifier(torch.flatten(x, 1))


class DummyBackend:
    """Loads a saved TinyCNN state into the manager (model override)."""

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
            raise CorruptedCheckpointError(f"Could not read checkpoint: {exc}") from exc
        state = checkpoint.get("model_state_dict")
        if state is None:
            raise CorruptedCheckpointError("Checkpoint missing 'model_state_dict'")
        model = TinyCNN(n_classes=int(checkpoint.get("num_classes", N_CLASSES)))
        model.load_state_dict(state, strict=True)
        model.to(self.device).eval()
        self._model = model
        tcfg = checkpoint.get("config") or {}
        return BackendInfo(
            model_name=tcfg.get("model_name", "tiny_cnn"),
            num_classes=int(tcfg.get("num_classes", N_CLASSES)),
            checkpoint_epoch=checkpoint.get("epoch"),
            checkpoint_stage=checkpoint.get("stage"),
            best_val_acc=checkpoint.get("best_val_acc"),
            val_acc=checkpoint.get("val_acc"),
            training_config=tcfg,
            ema_weights=False,
            backend=self.name,
        )

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        DummyBackend.forward_count += 1
        with torch.no_grad():
            return self._model(batch)

    @property
    def model(self) -> nn.Module | None:
        return self._model

    def close(self) -> None:
        self._model = None


# ---------------------------------------------------------------------------
# Preset CAM strategies (deterministic heatmaps)
# ---------------------------------------------------------------------------

def _center_blob(height: int = 95, width: int = 95) -> np.ndarray:
    yy, xx = np.mgrid[:height, :width]
    cy, cx = height / 2.0, width / 2.0
    return np.exp(-(((xx - cx) / (width * 0.18)) ** 2 + ((yy - cy) / (height * 0.18)) ** 2))


def _two_blobs(height: int = 95, width: int = 95) -> np.ndarray:
    map_ = np.zeros((height, width), dtype=np.float32)
    yy, xx = np.mgrid[:height, :width]
    map_ += np.exp(-(((xx - width * 0.2) / (width * 0.08)) ** 2 + ((yy - height * 0.3) / (height * 0.08)) ** 2))
    map_ += np.exp(-(((xx - width * 0.8) / (width * 0.08)) ** 2 + ((yy - height * 0.7) / (height * 0.08)) ** 2))
    return map_


class PresetCAM(CAMStrategy):
    name = "preset"

    def __init__(self, pattern: np.ndarray) -> None:
        self._pattern = pattern

    def compute(self, activations: torch.Tensor, gradients: torch.Tensor) -> np.ndarray:
        return self._pattern.astype(np.float32)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _clean_state():
    ModelManager.reset()
    clear_engine()
    DummyBackend.load_count = 0
    DummyBackend.forward_count = 0
    from ml.pytorch import gradcam
    yield
    clear_engine()
    ModelManager.close_all()
    for name in list(gradcam._METHOD_REGISTRY):
        if name.startswith("preset_"):
            del gradcam._METHOD_REGISTRY[name]


def _write_support_files(tmp_path: Path) -> None:
    (tmp_path / "classes.json").write_text(json.dumps({"breeds": CLASS_NAMES}))
    (tmp_path / "metadata.json").write_text(
        json.dumps({"training_completed": "2026-08-01T00:13:05+00:00", "version": "2.0.0"})
    )


def _write_checkpoint(tmp_path: Path, model: nn.Module, num_classes: int = N_CLASSES) -> Path:
    path = tmp_path / "model.pth"
    torch.save({
        "epoch": 37,
        "stage": 2,
        "model_state_dict": model.state_dict(),
        "best_val_acc": 0.9519,
        "val_acc": 0.9501,
        "num_classes": num_classes,
        "config": {"model_name": "efficientnet_b0", "num_classes": num_classes, "image_size": (380, 380)},
    }, path)
    return path


def _make_manager(tmp_path: Path, device: str = "cpu") -> ModelManager:
    torch.manual_seed(7)
    model = TinyCNN()
    checkpoint = _write_checkpoint(tmp_path, model)
    _write_support_files(tmp_path)
    cfg = InferenceConfig(
        checkpoint_path=checkpoint,
        class_names_path=tmp_path / "classes.json",
        metadata_path=tmp_path / "metadata.json",
        device=device,
        warmup=False,
        backend_factory=lambda c, dev: DummyBackend(c, dev),
    )
    return ModelManager(cfg).load()


def _register_preset_factory(name: str, pattern: np.ndarray) -> None:
    from ml.pytorch import gradcam

    class _Preset(PresetCAM):
        pass

    gradcam._METHOD_REGISTRY[name] = lambda pattern=pattern: PresetCAM(pattern)


def _make_prediction(
    class_name: str,
    confidence: float,
    probabilities: dict[str, float] | None = None,
) -> PredictionResult:
    if probabilities is None:
        rest = (100.0 - confidence) / (N_CLASSES - 1)
        probabilities = {name: rest for name in CLASS_NAMES if name != class_name}
        probabilities[class_name] = confidence
    metadata = ModelMetadata(
        model_name="tiny_cnn",
        model_version="2.0.0",
        num_classes=N_CLASSES,
        image_size=(380, 380),
        checkpoint_path="model.pth",
        checkpoint_epoch=37,
        checkpoint_stage=2,
        best_val_acc=0.9519,
        val_acc=0.9501,
        training_timestamp="2026-08-01T00:13:05+00:00",
        device="cpu",
        backend="dummy",
        ema_weights=False,
    )
    return PredictionResult(
        predicted_class=class_name,
        confidence=confidence,
        recognized=confidence >= 50.0,
        top5_predictions=(),
        probabilities=probabilities,
        timing=None,
        inference_time=1.0,
        model_name="tiny_cnn",
        image_size=(380, 380),
        device="cpu",
        request_id="test",
        metadata=metadata,
    )


def _png_bytes(size: tuple[int, int] = (400, 300)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 120, 40)).save(buffer, format="PNG")
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Target-layer detection & Grad-CAM math
# ---------------------------------------------------------------------------

def test_find_last_conv_layer_detects_final_conv(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    module, name = create_explainer("gradcam", manager.backend.model)._resolve_target_layer(
        manager.backend.model, None
    )
    assert name == "features.2"
    assert isinstance(module, nn.Conv2d)


def test_unsupported_architecture_without_conv() -> None:
    model = nn.Sequential(nn.Linear(16, 8), nn.Linear(8, 5))
    with pytest.raises(UnsupportedArchitectureError):
        create_explainer("gradcam", model)


def test_explicit_target_layer() -> None:
    model = TinyCNN()
    explainer = create_explainer("gradcam", model, target_layer="features.0")
    assert explainer._target_layer_name == "features.0"
    with pytest.raises(UnsupportedArchitectureError):
        create_explainer("gradcam", model, target_layer="does.not.exist")


def test_unknown_method_rejected() -> None:
    model = TinyCNN()
    with pytest.raises(UnsupportedArchitectureError):
        create_explainer("no_such_method", model)
    with pytest.raises(UnsupportedArchitectureError):
        ExplanationConfig(method="no_such_method")


def test_gradcam_output_properties() -> None:
    model = TinyCNN().eval()
    explainer = create_explainer("gradcam", model)
    tensor = torch.randn(1, 3, 380, 380)
    output = explainer.generate(tensor, class_idx=2)
    assert output.raw_cam.ndim == 2
    assert output.raw_cam.shape == (95, 95)
    assert output.raw_cam.dtype == np.float32
    assert output.forward_ms >= 0.0
    assert output.backward_ms >= 0.0
    assert np.all(output.raw_cam >= 0.0)
    assert np.isfinite(output.raw_cam).all()
    assert output.target_layer == "features.2"


def test_gradcam_normalized_map_in_unit_range() -> None:
    model = TinyCNN().eval()
    explainer = create_explainer("gradcam", model)
    output = explainer.generate(torch.randn(1, 3, 380, 380), class_idx=1)
    norm = normalize_map(output.raw_cam)
    assert float(norm.min()) >= 0.0
    assert float(norm.max()) <= 1.0


def test_hooks_removed_after_generate() -> None:
    model = TinyCNN().eval()
    explainer = create_explainer("gradcam", model)
    target = explainer._target_layer
    explainer.generate(torch.randn(1, 3, 380, 380), class_idx=0)
    assert len(target._forward_hooks) == 0
    assert len(target._backward_hooks) == 0
    assert len(target._forward_hooks_with_kwargs) == 0


def test_hooks_removed_on_backward_failure() -> None:
    model = TinyCNN().eval()
    explainer = create_explainer("gradcam", model)
    target = explainer._target_layer
    with pytest.raises(GradientComputationError):
        explainer.generate(torch.randn(1, 3, 380, 380), class_idx=999)
    assert len(target._forward_hooks) == 0
    assert len(target._backward_hooks) == 0


# ---------------------------------------------------------------------------
# Geometry helpers (synthetic maps)
# ---------------------------------------------------------------------------

def test_focus_regions_single_blob() -> None:
    blob = _center_blob()
    regions = detect_focus_regions(blob, top_k=3)
    assert len(regions) == 1
    assert 0.30 <= regions[0]["x"] <= 0.50
    assert 0.30 <= regions[0]["y"] <= 0.50
    assert 0.0 <= regions[0]["importance"] <= 1.0
    for key in ("x", "y", "width", "height", "importance"):
        assert key in regions[0]


def test_focus_regions_two_blobs() -> None:
    regions = detect_focus_regions(_two_blobs(), top_k=5)
    assert len(regions) == 2
    assert detect_multiple_subjects(regions) is True


def test_bbox_centered_on_blob() -> None:
    blob = _center_blob()
    bbox = estimate_bbox(blob)
    assert bbox["x"] > 0.0 and bbox["y"] > 0.0
    assert bbox["width"] < 1.0 and bbox["height"] < 1.0
    assert 0.0 <= bbox["x"] + bbox["width"] <= 1.0


def test_bbox_all_zero_map_falls_back() -> None:
    bbox = estimate_bbox(np.zeros((10, 10), dtype=np.float32))
    assert bbox["width"] == 1.0 and bbox["height"] == 1.0
    assert bbox["x"] == 0.0 and bbox["y"] == 0.0


def test_iou_math() -> None:
    assert iou({"x": 0.0, "y": 0.0, "width": 0.5, "height": 0.5},
               {"x": 0.25, "y": 0.25, "width": 0.5, "height": 0.5}) == pytest.approx(1.0 / 7.0)
    assert iou({"x": 0.0, "y": 0.0, "width": 0.1, "height": 0.1},
               {"x": 0.9, "y": 0.9, "width": 0.1, "height": 0.1}) == 0.0


def test_normalize_map_all_zero_safe() -> None:
    norm = normalize_map(np.zeros((8, 8)))
    assert np.isfinite(norm).all()
    assert float(norm.max()) == 0.0


def test_coverage_fraction() -> None:
    map_ = np.zeros((10, 10), dtype=np.float32)
    map_[:, 5:] = 1.0
    assert coverage_fraction(map_, threshold=0.5) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def test_render_heatmap_size_and_values() -> None:
    heatmap = render_heatmap(_center_blob(), (800, 600), colormap="turbo")
    assert heatmap.size == (800, 600)
    assert heatmap.mode == "RGB"
    assert np.isfinite(np.asarray(heatmap)).all()


def test_all_colormaps_produce_images() -> None:
    for name in list_colormaps():
        image = render_heatmap(_center_blob(), (64, 64), colormap=name)
        assert image.size == (64, 64)
    assert "turbo" in list_colormaps()
    assert "jet" in list_colormaps()
    assert "viridis" in list_colormaps()
    assert "magma" in list_colormaps()


def test_colormaps_differ() -> None:
    blob = _center_blob()
    turbo = apply_colormap(blob, "turbo")
    jet = apply_colormap(blob, "jet")
    assert not np.array_equal(turbo, jet)


def test_unknown_colormap_raises() -> None:
    with pytest.raises(VisualizationError):
        apply_colormap(_center_blob(), "no_such_colormap")


def test_overlay_alpha_semantics() -> None:
    red = Image.new("RGB", (10, 10), (255, 0, 0))
    blue = Image.new("RGB", (10, 10), (0, 0, 255))
    assert blend_overlay(red, blue, 0.0).getpixel((5, 5)) == (255, 0, 0)
    assert blend_overlay(red, blue, 1.0).getpixel((5, 5)) == (0, 0, 255)
    blended = blend_overlay(red, blue, 0.5).getpixel((5, 5))
    assert blended[0] == blended[2] == 127 or blended[0] == blended[2] == 128
    assert blended[1] == 0


def test_overlay_size_mismatch_raises() -> None:
    with pytest.raises(VisualizationError):
        blend_overlay(Image.new("RGB", (10, 10)), Image.new("RGB", (12, 12)), 0.5)


def test_side_by_side_width() -> None:
    images = [Image.new("RGB", (100, 50)), Image.new("RGB", (200, 100)), Image.new("RGB", (50, 100))]
    canvas = compose_side_by_side(*images, spacing=10)
    assert canvas.size == (200 + 200 + 50 + 20, 100)
    assert canvas.mode == "RGB"


def test_export_png_jpeg_webp(tmp_path: Path) -> None:
    image = Image.new("RGB", (32, 32), (10, 200, 90))
    png = save_image(image, tmp_path / "out.png")
    jpg = save_image(image, tmp_path / "out.jpg")
    webp = save_image(image, tmp_path / "out.webp")
    assert Image.open(png).size == (32, 32)
    assert Image.open(jpg).format == "JPEG"
    assert Image.open(webp).format == "WEBP"
    with pytest.raises(VisualizationError):
        save_image(image, tmp_path / "out.bmp")


def test_image_bytes_roundtrip() -> None:
    image = Image.new("RGB", (16, 16), (5, 5, 5))
    for fmt in ("PNG", "JPEG", "WEBP"):
        data = image_bytes(image, fmt)
        assert Image.open(io.BytesIO(data)).size == (16, 16)
    with pytest.raises(VisualizationError):
        image_bytes(image, "GIF")


# ---------------------------------------------------------------------------
# Engine end-to-end
# ---------------------------------------------------------------------------

def test_engine_full_result(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(config=ExplanationConfig(), manager=manager)
    prediction = manager.predict(_png_bytes())
    result = engine.generate_explanation(_png_bytes(), prediction=prediction)

    assert isinstance(result, ExplanationResult)
    assert result.predicted_class == prediction.predicted_class
    assert result.confidence == prediction.confidence
    assert result.heatmap.size == result.overlay_image.size
    assert result.side_by_side.size == (400 * 3 + 12 * 2, 300)
    assert result.original_image.size == (400, 300)
    assert result.raw_gradcam.ndim == 2
    assert result.raw_gradcam.shape == (95, 95)
    assert 0.0 <= result.bounding_box["x"] <= 1.0
    assert 0.0 <= result.bounding_box["y"] <= 1.0
    assert len(result.focus_regions) > 0
    assert result.explanation_text
    assert set(result.insights) == {
        "primary_evidence", "secondary_evidence", "regions_analyzed",
        "model_certainty", "potential_ambiguity",
    }
    for stage in ("preprocessing", "forward_pass", "gradient_computation",
                  "heatmap_generation", "overlay_rendering", "total"):
        assert result.timings[stage] >= 0.0
    assert result.inference_time == result.timings["total"]
    assert result.method == "gradcam"
    assert result.target_layer == "features.2"
    assert result.request_id


def test_engine_runs_prediction_internally(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(config=ExplanationConfig(), manager=manager)
    result = engine.generate_explanation(_png_bytes())
    assert result.predicted_class in CLASS_NAMES
    assert DummyBackend.forward_count == 1


def test_engine_reuses_provided_prediction(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(config=ExplanationConfig(), manager=manager)
    prediction = manager.predict(_png_bytes())
    assert DummyBackend.forward_count == 1
    engine.generate_explanation(_png_bytes(), prediction=prediction)
    assert DummyBackend.forward_count == 1


def test_engine_accepts_grayscale_and_rgba(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(config=ExplanationConfig(), manager=manager)
    gray = np.full((300, 400), 128, dtype=np.uint8)
    rgba = np.full((300, 400, 4), 90, dtype=np.uint8)
    assert engine.generate_explanation(gray).predicted_class in CLASS_NAMES
    assert engine.generate_explanation(rgba).predicted_class in CLASS_NAMES


def test_engine_rejects_invalid_input(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(config=ExplanationConfig(), manager=manager)
    with pytest.raises(CorruptedImageError):
        engine.generate_explanation(b"")
    with pytest.raises(CorruptedImageError):
        engine.generate_explanation(b"\x89PNG\r\n\x1a\nnot a real png")


def test_engine_alpha_configuration(tmp_path: Path) -> None:
    _register_preset_factory("preset_single", _center_blob())
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(
        config=ExplanationConfig(method="preset_single", alpha=0.7), manager=manager
    )
    result = engine.generate_explanation(_png_bytes(), prediction=_make_prediction("Beagle", 90.0))
    assert result.overlay_image.size == result.original_image.size


def test_engine_export_without_recomputation(tmp_path: Path) -> None:
    _register_preset_factory("preset_single", _center_blob())
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(
        config=ExplanationConfig(method="preset_single"), manager=manager
    )
    result = engine.generate_explanation(_png_bytes(), prediction=_make_prediction("Beagle", 90.0))
    out_dir = tmp_path / "exported"
    first = result.export_all(out_dir, prefix="exp")
    second = result.export_all(out_dir, prefix="exp")
    assert first and second
    for path_a, path_b in zip(first, second):
        assert path_a.read_bytes() == path_b.read_bytes()
    jpg = result.export(tmp_path / "overlay.jpg", artifact="overlay")
    assert Image.open(jpg).format == "JPEG"
    with pytest.raises(VisualizationError):
        result.export(tmp_path / "x.png", artifact="nope")


def test_engine_serialization(tmp_path: Path) -> None:
    _register_preset_factory("preset_single", _center_blob())
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(
        config=ExplanationConfig(method="preset_single"), manager=manager
    )
    result = engine.generate_explanation(_png_bytes(), prediction=_make_prediction("Beagle", 90.0))
    payload = result.to_dict()
    assert payload["predicted_class"] == "Beagle"
    assert payload["confidence"] == 90.0
    assert "timings_ms" in payload
    assert "explanation_text" in payload
    assert len(result.image_bytes("overlay", "PNG")) > 0


# ---------------------------------------------------------------------------
# Confidence interpretation & subject detection
# ---------------------------------------------------------------------------

def test_low_confidence_detection(tmp_path: Path) -> None:
    _register_preset_factory("preset_single", _center_blob())
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(
        config=ExplanationConfig(method="preset_single", low_confidence_threshold_pct=70.0),
        manager=manager,
    )
    blurry = Image.new("RGB", (400, 300), (128, 128, 128))
    result = engine.generate_explanation(blurry, prediction=_make_prediction("Beagle", 45.0))
    assert result.low_confidence is True
    assert "Low Confidence Prediction" in result.explanation_text
    assert result.low_confidence_reasons
    assert "blurry image" in result.low_confidence_reasons
    assert all(isinstance(r, str) and r for r in result.low_confidence_reasons)
    assert "not confident" in result.explanation_text


def test_high_confidence_explanation_text(tmp_path: Path) -> None:
    _register_preset_factory("preset_single", _center_blob())
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(
        config=ExplanationConfig(method="preset_single"), manager=manager
    )
    probs = {name: 1.0 for name in CLASS_NAMES}
    probs["Beagle"] = 96.0
    result = engine.generate_explanation(
        _png_bytes(), prediction=_make_prediction("Beagle", 96.0, probs)
    )
    assert result.low_confidence is False
    assert result.low_confidence_reasons == []
    assert "highly confident" in result.explanation_text
    assert "Beagle" in result.explanation_text or "96.0%" in result.explanation_text
    assert "Multiple subjects" not in result.explanation_text


def test_multiple_subjects_detection(tmp_path: Path) -> None:
    _register_preset_factory("preset_double", _two_blobs())
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(
        config=ExplanationConfig(method="preset_double"), manager=manager
    )
    result = engine.generate_explanation(_png_bytes(), prediction=_make_prediction("Beagle", 88.0))
    assert result.multiple_subjects is True
    assert result.multiple_subjects_message == "Multiple subjects detected. Prediction may be unreliable."
    assert "Multiple subjects detected" in result.explanation_text
    assert len(result.focus_regions) == 2


def test_ambiguous_top2_mentions_runner_up(tmp_path: Path) -> None:
    _register_preset_factory("preset_single", _center_blob())
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(
        config=ExplanationConfig(method="preset_single"), manager=manager
    )
    probs = {"Beagle": 54.0, "Basset Hound": 46.0, "Siamese Cat": 0.0,
             "Abyssinian Cat": 0.0, "American Bulldog": 0.0}
    result = engine.generate_explanation(
        _png_bytes(), prediction=_make_prediction("Beagle", 54.0, probs)
    )
    assert "Basset Hound" in result.insights["potential_ambiguity"]


# ---------------------------------------------------------------------------
# Concurrency & lifecycle
# ---------------------------------------------------------------------------

def test_concurrent_explanations_are_consistent(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(config=ExplanationConfig(), manager=manager)
    image = _png_bytes()
    expected = engine.generate_explanation(image).predicted_class

    def run(_: int) -> str:
        result = engine.generate_explanation(image)
        return result.predicted_class

    with ThreadPoolExecutor(max_workers=8) as pool:
        classes = list(pool.map(run, range(16)))
    assert all(cls == expected for cls in classes)
    target = engine._get_explainer()._target_layer
    assert len(target._forward_hooks) == 0
    assert len(target._backward_hooks) == 0


def test_repeated_calls_stable(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(config=ExplanationConfig(), manager=manager)
    image = _png_bytes()
    first = engine.generate_explanation(image)
    for _ in range(5):
        result = engine.generate_explanation(image)
        assert result.predicted_class == first.predicted_class
        assert np.isfinite(result.raw_gradcam).all()
    target = engine._get_explainer()._target_layer
    assert len(target._forward_hooks) == 0


def test_engine_close_releases_state(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    engine = ExplanationEngine(config=ExplanationConfig(), manager=manager)
    engine.generate_explanation(_png_bytes())
    engine.close()
    assert engine._get_explainer() is not None  # lazy rebuild is cheap


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_inference(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path, device="cuda")
    engine = ExplanationEngine(config=ExplanationConfig(), manager=manager)
    result = engine.generate_explanation(_png_bytes())
    assert result.device.startswith("cuda")
    assert np.isfinite(result.raw_gradcam).all()
    assert result.overlay_image.size == (400, 300)
    target = engine._get_explainer()._target_layer
    assert len(target._forward_hooks) == 0
