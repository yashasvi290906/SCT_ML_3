"""Explainability engine — orchestrates prediction + CAM + visualization.

The engine owns an *independent* model instance (loaded from the same
checkpoint as inference) so explainability can never interfere with the
live inference service.  It produces identical predictions to the inference
pipeline because it reuses the exact same preprocessing transform and runs
the same forward pass (with gradients enabled only while CAMs are needed).

Hooks are registered only for the duration of each ``explain`` call and are
removed before it returns, so normal inference latency is never affected.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn

from app.services.explainability.base import CAMStrategy, CamConfig
from app.services.explainability.explanation import (
    ActivationStats,
    build_explanation,
    compute_activation_stats,
)
from app.services.explainability.factory import CAMFactory
from app.services.explainability.utils import (
    DEFAULT_COLORMAP,
    DEFAULT_OPACITY,
    ExplainabilityError,
    InvalidImageError,
    load_image,
    max_normalize,
    peak_memory_mb,
    timed_ms,
    validate_colormap,
    validate_image_array,
    validate_opacity,
)
from app.services.explainability.visualization import (
    colorize_heatmap,
    draw_activation_region,
    overlay_heatmap,
    render_prediction_card,
)
from app.services.inference.preprocessing import PreprocessingPipeline

logger = logging.getLogger(__name__)


@dataclass
class PredictionExplanation:
    """Complete explanation output for one image."""

    image_path: str | None
    prediction: str
    confidence: float
    top3: list[dict[str, float]] = field(default_factory=list)
    class_names: list[str] = field(default_factory=list)
    method: str = "gradcam"
    target_layer: str = ""
    heatmaps: dict[int, np.ndarray] = field(default_factory=dict)
    overlays: dict[int, np.ndarray] = field(default_factory=dict)
    raw_cams: dict[int, np.ndarray] = field(default_factory=dict)
    activation_stats: dict[int, dict[str, Any]] = field(default_factory=dict)
    explanations: dict[int, dict[str, Any]] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    peak_memory_mb: float | None = None
    saved_files: list[Path] = field(default_factory=list)

    def primary_class(self) -> int:
        """Predicted class index, falling back to the first explained class."""
        predicted = self.top3[0]["index"] if self.top3 else None
        if predicted is not None and predicted in self.heatmaps:
            return predicted
        return min(self.heatmaps) if self.heatmaps else 0

    def to_summary(self) -> dict[str, Any]:
        return {
            "image_path": self.image_path,
            "prediction": self.prediction,
            "confidence": round(self.confidence, 4),
            "top3": [
                {"breed": t["breed"], "confidence": round(t["confidence"], 4)}
                for t in self.top3
            ],
            "method": self.method,
            "target_layer": self.target_layer,
            "activation_stats": self.activation_stats,
            "explanations": self.explanations,
            "timings": self.timings,
            "peak_memory_mb": self.peak_memory_mb,
            "saved_files": [str(p) for p in self.saved_files],
        }


class ExplainabilityEngine:
    """Batch-aware explainability service for images, folders and datasets."""

    def __init__(
        self,
        checkpoint_path: str | Path = "ml/pytorch/checkpoints/best_model.pth",
        model: nn.Module | None = None,
        method: str = "gradcam",
        target_layer: str | None = None,
        device: torch.device | None = None,
        top_k: int = 3,
        opacity: float = DEFAULT_OPACITY,
        colormap: str = DEFAULT_COLORMAP,
        output_dir: str | Path | None = None,
        activation_threshold: float = 0.6,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.method = method
        self.target_layer = target_layer
        from ml.pytorch.config import config as ml_config

        self.device = device or torch.device(ml_config.device)
        self.top_k = int(top_k)
        self.opacity = validate_opacity(opacity)
        self.colormap = validate_colormap(colormap)
        self.output_dir = Path(output_dir) if output_dir else None
        self.activation_threshold = activation_threshold
        self.class_names: list[str] = self._load_class_names()

        if model is not None:
            self.model = model
        else:
            self.model = self._load_checkpoint_model()

        self.model.to(self.device).eval()
        self.strategy: CAMStrategy = CAMFactory.create(
            method, self.model, target_layer, self.device, CamConfig()
        )
        self.preprocessing = PreprocessingPipeline()
        logger.info(
            "ExplainabilityEngine ready: method=%s target=%s device=%s top_k=%d "
            "opacity=%.1f colormap=%s output=%s",
            self.method, self.strategy.target_name, self.device,
            self.top_k, self.opacity, self.colormap,
            self.output_dir or "(none — arrays only)",
        )

    # ------------------------------------------------------------------
    # Model / metadata loading
    # ------------------------------------------------------------------

    @staticmethod
    def _load_class_names() -> list[str]:
        from ml.pytorch.config import config as ml_config

        meta_path = ml_config.processed_dir / "feature_metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                return list(json.load(f).get("breeds", []))
        logger.warning("Class metadata not found: %s", meta_path)
        return []

    def _load_checkpoint_model(self) -> nn.Module:
        if not self.checkpoint_path.exists():
            raise ExplainabilityError(
                f"Checkpoint not found: {self.checkpoint_path}. Train a model first."
            )
        checkpoint = torch.load(
            str(self.checkpoint_path), map_location="cpu", weights_only=True,
        )
        from ml.pytorch.model import build_model

        model = build_model()
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("Loaded checkpoint: %s", self.checkpoint_path)
        return model

    # ------------------------------------------------------------------
    # Core explain operation
    # ------------------------------------------------------------------

    def explain_image(
        self,
        image: np.ndarray,
        target_classes: list[int] | None = None,
        image_path: str | None = None,
        opacity: float | None = None,
        colormap: str | None = None,
    ) -> PredictionExplanation:
        """Explain a single RGB image (preprocessing → forward → CAMs).

        ``opacity``/``colormap`` override the engine defaults and only
        affect rendering — the engine's model and strategy are shared, so
        callers can vary render parameters without a model reload.
        """
        validate_image_array(image)
        start_total = time.perf_counter()
        eff_opacity = validate_opacity(self.opacity if opacity is None else opacity)
        eff_colormap = validate_colormap(self.colormap if colormap is None else colormap)

        tensor = torch.from_numpy(
            self.preprocessing.from_numpy(image).tensor
        ).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        output = self.strategy.explain(tensor, target_classes)
        inference_ms = timed_ms(t0)
        probs = output.probs[0].detach().cpu().numpy()
        logits = output.logits[0].detach().cpu().numpy()

        top_indices = np.argsort(probs)[::-1][: self.top_k]
        top3 = [
            {
                "index": int(idx),
                "breed": self.class_names[int(idx)] if self.class_names else str(int(idx)),
                "confidence": float(probs[idx]),
            }
            for idx in top_indices
        ]
        prediction = top3[0]["breed"]
        confidence = float(probs[top_indices[0]])

        t0 = time.perf_counter()
        heatmaps: dict[int, np.ndarray] = {}
        raw_cams: dict[int, np.ndarray] = {}
        stats_map: dict[int, dict[str, Any]] = {}
        explanations: dict[int, dict[str, Any]] = {}
        for result in output.results:
            cls = result.target_class
            raw_cams[cls] = result.cam[0]
            heat_orig = cv2.resize(
                result.heatmaps[0],
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            heat_orig = max_normalize(heat_orig)
            heatmaps[cls] = heat_orig
            stats = compute_activation_stats(heat_orig, self.activation_threshold)
            stats_map[cls] = stats.to_dict()
            explanations[cls] = build_explanation(
                heat_orig, stats, prediction, confidence, self.method,
                self.activation_threshold,
            )
        heatmap_ms = timed_ms(t0)

        t0 = time.perf_counter()
        overlays: dict[int, np.ndarray] = {}
        for cls, heat in heatmaps.items():
            overlays[cls] = overlay_heatmap(
                image, heat, eff_colormap, eff_opacity,
            )
        overlay_ms = timed_ms(t0)

        saved: list[Path] = []
        if self.output_dir is not None:
            t0 = time.perf_counter()
            saved = self._save_artifacts(image, heatmaps, raw_cams, overlays,
                                         stats_map, explanations, top3,
                                         prediction, confidence, image_path,
                                         eff_colormap)
            overlay_ms += timed_ms(t0)

        peak = peak_memory_mb(self.device)
        total_ms = timed_ms(start_total)
        timings = {
            "inference_ms": round(inference_ms, 2),
            "heatmap_ms": round(heatmap_ms, 2),
            "overlay_ms": round(overlay_ms, 2),
            "total_ms": round(total_ms, 2),
        }

        result = PredictionExplanation(
            image_path=image_path,
            prediction=prediction,
            confidence=confidence,
            top3=top3,
            class_names=self.class_names,
            method=self.method,
            target_layer=self.strategy.target_name,
            heatmaps=heatmaps,
            overlays=overlays,
            raw_cams=raw_cams,
            activation_stats=stats_map,
            explanations=explanations,
            timings=timings,
            peak_memory_mb=round(peak, 2) if peak is not None else None,
            saved_files=saved,
        )
        logger.info(
            "Explained %s -> %s (%.2f%%) [target=%s inference=%.1fms heatmap=%.1fms "
            "overlay=%.1fms peak=%.1fMB]",
            image_path or "image", prediction, confidence * 100,
            self.strategy.target_name, inference_ms, heatmap_ms, overlay_ms,
            peak or 0.0,
        )
        return result

    def explain_images(
        self,
        images: list[np.ndarray],
        target_classes: list[int] | None = None,
        image_paths: list[str] | None = None,
        batch_size: int = 1,
    ) -> list[PredictionExplanation]:
        """Explain a list of images in batches (single forward per batch)."""
        results: list[PredictionExplanation] = []
        for start in range(0, len(images), max(1, batch_size)):
            chunk = images[start:start + batch_size]
            for i, image in enumerate(chunk):
                path = image_paths[start + i] if image_paths else None
                results.append(self.explain_image(image, target_classes, path))
        return results

    # ------------------------------------------------------------------
    # Batch modes
    # ------------------------------------------------------------------

    def explain_folder(
        self,
        folder: str | Path,
        limit: int | None = None,
    ) -> list[PredictionExplanation]:
        """Explain every image in a folder (non-recursive)."""
        folder = Path(folder)
        if not folder.is_dir():
            raise InvalidImageError(f"Folder not found: {folder}")
        paths = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        if limit is not None:
            paths = paths[:limit]
        if not paths:
            logger.warning("No images found in %s", folder)
            return []
        logger.info("Explaining %d images from %s", len(paths), folder)
        return self.explain_images(
            [load_image(p) for p in paths],
            image_paths=[str(p) for p in paths],
        )

    def explain_dataset(
        self,
        limit: int | None = None,
    ) -> list[PredictionExplanation]:
        """Explain images from the validation split (identical to training split)."""
        from sklearn.model_selection import train_test_split

        from ml.pytorch.config import config as ml_config
        from ml.pytorch.dataset import OxfordPetsDataset

        labels = np.load(str(ml_config.processed_dir / "labels.npy"))
        indices = np.arange(len(labels))

        _, idx_test, _, _ = train_test_split(
            indices, labels, test_size=ml_config.test_split,
            random_state=ml_config.random_seed, stratify=labels,
        )
        val_frac = ml_config.val_split / (1 - ml_config.test_split)
        idx_temp, idx_val, _, _ = train_test_split(
            idx_test, labels[idx_test], test_size=val_frac,
            random_state=ml_config.random_seed, stratify=labels[idx_test],
        )

        dataset = OxfordPetsDataset(ml_config.data_dir, indices=idx_val.tolist())
        paths = [s[0] for s in dataset.samples]
        if limit is not None:
            paths = paths[:limit]
        logger.info("Explaining %d validation images (split seed=%d)",
                    len(paths), ml_config.random_seed)
        return self.explain_images(
            [load_image(p) for p in paths],
            image_paths=[str(p) for p in paths],
        )

    # ------------------------------------------------------------------
    # Artifact saving
    # ------------------------------------------------------------------

    def _save_artifacts(
        self,
        image: np.ndarray,
        heatmaps: dict[int, np.ndarray],
        raw_cams: dict[int, np.ndarray],
        overlays: dict[int, np.ndarray],
        stats_map: dict[int, dict[str, Any]],
        explanations: dict[int, dict[str, Any]],
        top3: list[dict[str, float]],
        prediction: str,
        confidence: float,
        image_path: str | None,
        colormap: str = DEFAULT_COLORMAP,
    ) -> list[Path]:
        assert self.output_dir is not None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        stem = self._stem_for(image_path)

        saved: list[Path] = []
        original_path = self.output_dir / f"{stem}_original.png"
        cv2.imwrite(str(original_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        saved.append(original_path)

        primary = top3[0]["index"] if top3 and top3[0]["index"] in heatmaps else min(heatmaps)
        for cls, heat in heatmaps.items():
            suffix = "" if cls == primary else f"_class{cls}"
            heat_path = self.output_dir / f"{stem}_heatmap{suffix}.png"
            cv2.imwrite(str(heat_path), cv2.cvtColor(
                colorize_heatmap(heat, self.colormap), cv2.COLOR_RGB2BGR,
            ))
            saved.append(heat_path)

            raw_path = self.output_dir / f"{stem}_raw_cam{suffix}.png"
            cv2.imwrite(str(raw_path), (heat * 255).astype(np.uint8))
            saved.append(raw_path)

            overlay_path = self.output_dir / f"{stem}_overlay{suffix}.png"
            cv2.imwrite(str(overlay_path), cv2.cvtColor(
                overlays[cls], cv2.COLOR_RGB2BGR,
            ))
            saved.append(overlay_path)

        card_path = self.output_dir / f"{stem}_card.png"
        card = render_prediction_card(
            image_rgb=image,
            heatmap=heatmaps[primary],
            overlay=overlays[primary],
            prediction=prediction,
            confidence=confidence,
            top3=[(t["breed"], t["confidence"]) for t in top3],
            stats=stats_map[primary],
            explanation=explanations[primary],
            method=self.method,
            target_layer=self.strategy.target_name,
            colormap=self.colormap,
        )
        cv2.imwrite(str(card_path), cv2.cvtColor(card, cv2.COLOR_RGB2BGR))
        saved.append(card_path)

        for path in saved:
            logger.info("Saved artifact: %s", path)
        return saved

    @staticmethod
    def _stem_for(image_path: str | None) -> str:
        if image_path:
            stem = Path(image_path).stem
        else:
            stem = "image"
        stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)
        return stem or "image"

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Remove hooks and release GPU memory. Safe to call repeatedly."""
        self.strategy.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("ExplainabilityEngine closed")

    def __enter__(self) -> "ExplainabilityEngine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
