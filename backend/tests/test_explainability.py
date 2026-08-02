"""Tests for the explainability package.

These tests use a tiny deterministic CNN that mirrors the structure of the
production models (``features`` + ``classifier``), so no pretrained weights
or checkpoints are required.  All CAM machinery is architecture-agnostic and
exercised against the real hook/backward pipeline.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from app.services.explainability import (
    CAMFactory,
    ExplainabilityEngine,
    InvalidImageError,
)
from app.services.explainability.utils import (
    decode_image_bytes,
    heatmap_to_uint8,
    load_image,
    max_normalize,
)

N_CLASSES = 5


class TinyCNN(nn.Module):
    """Minimal stand-in: features(conv stack) -> avgpool -> classifier."""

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
def model() -> nn.Module:
    torch.manual_seed(0)
    tiny = TinyCNN()
    tiny.eval()
    return tiny


def _image(size: int = 64) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    rgb = np.stack([
        (x * 255 // max(1, size - 1)).astype(np.uint8),
        (y * 255 // max(1, size - 1)).astype(np.uint8),
        np.full((size, size), 128, dtype=np.uint8),
    ], axis=-1)
    return rgb


def _engine(model: nn.Module, method: str = "gradcam", **kwargs) -> ExplainabilityEngine:
    return ExplainabilityEngine(model=model, method=method, **kwargs)


class TestHeatmapGeneration:
    def test_heatmap_shape_and_range(self, model):
        with _engine(model) as engine:
            result = engine.explain_image(_image())
        cls = result.primary_class()
        heat = result.heatmaps[cls]
        assert heat.shape == (64, 64)
        assert heat.dtype == np.float32
        assert np.isfinite(heat).all()
        assert heat.min() >= 0.0 and heat.max() <= 1.0
        assert heat.max() > 0.0, "heatmap must contain signal"

    def test_heatmap_resolution_matches_original(self, model):
        with _engine(model) as engine:
            result = engine.explain_image(_image(size=96))
        heat = result.heatmaps[result.primary_class()]
        assert heat.shape == (96, 96)

    def test_raw_cam_generated(self, model):
        with _engine(model) as engine:
            result = engine.explain_image(_image())
        cam = result.raw_cams[result.primary_class()]
        assert cam.ndim == 2
        assert np.isfinite(cam).all()


class TestOverlay:
    def test_overlay_dimensions_and_dtype(self, model):
        with _engine(model) as engine:
            result = engine.explain_image(_image())
        overlay = result.overlays[result.primary_class()]
        assert overlay.shape == (64, 64, 3)
        assert overlay.dtype == np.uint8

    def test_opacity_clamped(self, model):
        with _engine(model, opacity=1.5) as engine:
            assert engine.opacity == 1.0
            overlay = engine.explain_image(_image()).overlays[0]
        assert overlay.dtype == np.uint8

    def test_all_colormaps(self, model):
        for cmap in ("jet", "inferno", "viridis", "magma"):
            with _engine(model, colormap=cmap) as engine:
                overlay = engine.explain_image(_image()).overlays[0]
            assert overlay.shape == (64, 64, 3), cmap

    def test_heatmap_uint8_conversion(self):
        heat = np.array([[0.0, 0.5], [1.0, 0.25]], dtype=np.float32)
        out = heatmap_to_uint8(heat)
        assert out.dtype == np.uint8
        assert out.max() == 255

    def test_max_normalize_no_nan(self):
        zeros = np.zeros((4, 4), dtype=np.float32)
        assert max_normalize(zeros).sum() == 0.0
        with_nan = np.array([[np.nan, 5.0]], dtype=np.float32)
        assert np.isfinite(max_normalize(with_nan)).all()


class TestHookCleanup:
    def test_no_hooks_remain(self, model):
        engine = _engine(model)
        engine.explain_image(_image())
        target = model.features[-1]
        assert len(target._forward_hooks) == 0
        assert len(target._backward_hooks) == 0
        engine.close()

    def test_hooks_removed_after_failure(self, model):
        engine = _engine(model)
        with pytest.raises(Exception):
            engine.explain_image(np.zeros((1, 1, 3), dtype=np.uint8))
        target = model.features[-1]
        assert len(target._forward_hooks) == 0
        assert len(target._backward_hooks) == 0
        engine.close()


class TestBatchInference:
    def test_batch_matches_single(self, model):
        img_a, img_b = _image(), _image(size=80)
        with _engine(model) as engine:
            single_a = engine.explain_image(img_a)
            single_b = engine.explain_image(img_b)
            batch = engine.explain_images([img_a, img_b], batch_size=2)
        assert batch[0].prediction == single_a.prediction
        assert batch[1].prediction == single_b.prediction
        heat_a = batch[0].heatmaps[batch[0].primary_class()]
        assert heat_a.shape == (64, 64)

    def test_batch_size_two_results(self, model):
        with _engine(model) as engine:
            results = engine.explain_images([_image(), _image()], batch_size=1)
        assert len(results) == 2

    def test_multiple_target_classes(self, model):
        with _engine(model) as engine:
            result = engine.explain_image(_image(), target_classes=[0, 1])
        assert set(result.heatmaps) == {0, 1}
        assert set(result.explanations) == {0, 1}


class TestDevices:
    def test_cpu_compatible(self, model):
        engine = _engine(model, device=torch.device("cpu"))
        engine.explain_image(_image())
        assert engine.device.type == "cpu"
        engine.close()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_compatible(self, model):
        engine = _engine(model, device=torch.device("cuda"))
        result = engine.explain_image(_image())
        assert result.heatmaps[result.primary_class()].shape == (64, 64)
        engine.close()


class TestInvalidInputs:
    def test_invalid_image_array(self, model):
        with _engine(model) as engine:
            with pytest.raises(InvalidImageError):
                engine.explain_image(np.zeros((1, 1, 3), dtype=np.uint8))
            with pytest.raises(InvalidImageError):
                engine.explain_image(None)

    def test_corrupted_image_file(self, tmp_path, model):
        bad = tmp_path / "corrupt.jpg"
        bad.write_bytes(b"this is not an image at all")
        with pytest.raises(InvalidImageError):
            load_image(bad)

    def test_missing_image_file(self, tmp_path, model):
        with pytest.raises(InvalidImageError):
            load_image(tmp_path / "missing.jpg")

    def test_corrupted_bytes(self):
        with pytest.raises(InvalidImageError):
            decode_image_bytes(b"not an image")

    def test_empty_bytes(self):
        with pytest.raises(InvalidImageError):
            decode_image_bytes(b"")


class TestMethods:
    @pytest.mark.parametrize("method", ["gradcam", "gradcam++", "gradcampp", "hirescam"])
    def test_each_method_produces_heatmap(self, model, method):
        with _engine(model, method=method) as engine:
            result = engine.explain_image(_image())
        heat = result.heatmaps[result.primary_class()]
        assert heat.shape == (64, 64)
        assert np.isfinite(heat).all()

    def test_factory_unknown_method(self, model):
        with pytest.raises(ValueError):
            CAMFactory.create("not_a_method", model)

    def test_factory_registry(self):
        assert {"gradcam", "gradcam++", "hirescam"} <= set(CAMFactory.available())


class TestOutputs:
    def test_activation_stats(self, model):
        with _engine(model) as engine:
            result = engine.explain_image(_image())
        stats = result.activation_stats[result.primary_class()]
        assert 0.0 <= stats["coverage"] <= 1.0
        assert stats["bbox"]["width"] > 0
        assert 0.0 <= stats["center"]["x"] <= 1.0

    def test_explanation_structure(self, model):
        with _engine(model) as engine:
            result = engine.explain_image(_image())
        text = result.explanations[result.primary_class()]
        for key in ("summary", "focus_regions", "most_influential_region",
                    "activation_coverage", "bounding_rectangle", "center_point"):
            assert key in text
        assert isinstance(text["anatomical_hints"], list)

    def test_summary_serializable(self, model):
        import json

        with _engine(model) as engine:
            summary = engine.explain_image(_image()).to_summary()
        json.dumps(summary)  # must not raise

    def test_top3(self, model):
        with _engine(model) as engine:
            result = engine.explain_image(_image())
        assert len(result.top3) == 3
        assert result.top3[0]["index"] == result.primary_class()
