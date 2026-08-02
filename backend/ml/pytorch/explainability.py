"""Production-ready explainability engine plugging into ``ModelManager``.

``ExplanationEngine.generate_explanation(image, prediction)`` produces a
complete, visual and textual explanation for one prediction:

* Grad-CAM activation map (extensible method registry in ``gradcam.py``),
* smooth high-resolution heatmap + overlay + side-by-side comparison,
* normalized bounding box and ranked focus regions,
* a confidence interpretation built exclusively from measurable signals
  (activation geometry, distribution sharpness, blur, lighting, edge
  distraction) - never hallucinated facts,
* low-confidence diagnostics and multiple-subject detection,
* per-stage timing, structured logging, hook cleanup and CUDA-OOM
  handling.

The engine reuses the loaded model, preprocessing and class names from
``ModelManager`` - no second checkpoint, no redundant prediction forward
pass (pass a ``PredictionResult`` to skip it entirely).
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ml.pytorch.gradcam import create_explainer, list_methods
from ml.pytorch.inference import InferenceError, ModelManager, PredictionResult
from ml.pytorch.utils import (
    ExplainabilityError,
    Timer,
    UnsupportedArchitectureError,
    VisualizationError,
    blur_score,
    coverage_fraction,
    describe_bbox,
    detect_focus_regions,
    detect_multiple_subjects,
    edge_activation_ratio,
    estimate_bbox,
    mean_brightness,
    most_influential_cell,
    normalize_map,
    timed_section,
)
from ml.pytorch.visualization import (
    blend_overlay,
    compose_side_by_side,
    image_bytes,
    render_heatmap,
    save_image,
)

logger = logging.getLogger("ml.pytorch.explainability")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExplanationConfig:
    """Tunables for explanation generation."""

    method: str = "gradcam"
    target_layer: str | None = None
    colormap: str = "turbo"
    alpha: float = 0.5
    heatmap_scale: float = 1.0
    max_render_side: int = 1024
    low_confidence_threshold_pct: float = 70.0
    region_threshold: float = 0.5
    focus_regions_top_k: int = 3
    focus_min_importance: float = 0.2
    blur_threshold: float = 120.0
    dark_threshold: float = 40.0
    bright_threshold: float = 215.0
    multiple_subject_min_importance: float = 0.3
    multiple_subject_max_iou: float = 0.25
    side_by_side: bool = True
    top2_ambiguity_gap_pct: float = 10.0

    def __post_init__(self) -> None:
        if self.method not in list_methods():
            raise UnsupportedArchitectureError(
                f"Unknown explainability method '{self.method}'. "
                f"Available: {list_methods()}"
            )
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")


# ---------------------------------------------------------------------------
# Result schema
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExplanationResult:
    """Complete explanation for a single prediction."""

    predicted_class: str
    confidence: float
    recognized: bool
    heatmap: Image.Image
    overlay_image: Image.Image
    original_image: Image.Image
    side_by_side: Image.Image
    raw_gradcam: np.ndarray
    bounding_box: dict[str, float]
    focus_regions: list[dict[str, float]]
    explanation_text: str
    insights: dict[str, str]
    low_confidence: bool
    low_confidence_reasons: list[str]
    multiple_subjects: bool
    multiple_subjects_message: str
    timings: dict[str, float]
    inference_time: float
    method: str
    target_layer: str
    model_name: str
    image_size: tuple[int, int]
    device: str
    request_id: str

    # -- serialization -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Structured JSON-safe summary (images excluded)."""
        return {
            "predicted_class": self.predicted_class,
            "confidence": self.confidence,
            "recognized": self.recognized,
            "heatmap_size": self.heatmap.size,
            "overlay_size": self.overlay_image.size,
            "original_size": self.original_image.size,
            "bounding_box": self.bounding_box,
            "focus_regions": self.focus_regions,
            "explanation_text": self.explanation_text,
            "insights": self.insights,
            "low_confidence": self.low_confidence,
            "low_confidence_reasons": self.low_confidence_reasons,
            "multiple_subjects": self.multiple_subjects,
            "multiple_subjects_message": self.multiple_subjects_message,
            "timings_ms": self.timings,
            "inference_time_ms": self.inference_time,
            "method": self.method,
            "target_layer": self.target_layer,
            "model_name": self.model_name,
            "image_size": list(self.image_size),
            "device": self.device,
            "request_id": self.request_id,
        }

    # -- export (no recomputation) -----------------------------------------

    def export(self, path: str | Path, artifact: str = "overlay", fmt: str | None = None) -> Path:
        """Save one artifact (overlay | heatmap | original | side_by_side)."""
        image = self._artifact(artifact)
        return save_image(image, path, fmt=fmt)

    def export_all(self, directory: str | Path, prefix: str = "explanation") -> list[Path]:
        """Save all four artifacts as PNGs and return their paths."""
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
        paths = [
            save_image(self.original_image, folder / f"{prefix}_original.png"),
            save_image(self.heatmap, folder / f"{prefix}_heatmap.png"),
            save_image(self.overlay_image, folder / f"{prefix}_overlay.png"),
            save_image(self.side_by_side, folder / f"{prefix}_comparison.png"),
        ]
        return paths

    def image_bytes(self, artifact: str = "overlay", fmt: str = "PNG") -> bytes:
        """Serialize one artifact to bytes without disk I/O."""
        return image_bytes(self._artifact(artifact), fmt=fmt)

    def _artifact(self, artifact: str) -> Image.Image:
        mapping = {
            "overlay": self.overlay_image,
            "heatmap": self.heatmap,
            "original": self.original_image,
            "side_by_side": self.side_by_side,
        }
        image = mapping.get(artifact)
        if image is None:
            raise VisualizationError(
                f"Unknown artifact '{artifact}'. "
                f"Available: {', '.join(mapping)}"
            )
        return image


# ---------------------------------------------------------------------------
# Confidence interpretation (grounded in measurable signals)
# ---------------------------------------------------------------------------

def _certainty_label(confidence: float) -> str:
    if confidence >= 90.0:
        return "highly confident"
    if confidence >= 70.0:
        return "confident"
    return "not confident"


def _distribution_entropy(probabilities: dict[str, float] | None) -> float | None:
    if not probabilities:
        return None
    values = np.clip(np.asarray(list(probabilities.values()), dtype=np.float64) / 100.0, 1e-12, 1.0)
    return float(-(values * np.log(values)).sum())


def _build_insights(
    confidence: float,
    probabilities: dict[str, float] | None,
    heatmap: np.ndarray,
    bbox: dict[str, float],
    focus_regions: list[dict[str, float]],
    multiple_subjects: bool,
    config: ExplanationConfig,
) -> dict[str, str]:
    peak = float(heatmap.max()) if heatmap.size else 0.0
    coverage = coverage_fraction(heatmap, config.region_threshold)
    cell = most_influential_cell(heatmap)
    bbox_description = describe_bbox(bbox)

    top2_name = None
    top2_conf = None
    if probabilities:
        ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
        if len(ranked) >= 2:
            top2_name, top2_conf = ranked[1]
    gap = confidence - (top2_conf or 0.0)
    primary = (
        f"Strongest activations are concentrated in the {cell} of the image "
        f"({bbox_description}), covering {coverage * 100:.0f}% of pixels with "
        f"peak activation {peak:.2f}."
    )
    if top2_name is not None and gap >= config.top2_ambiguity_gap_pct:
        secondary = (
            f"The runner-up ({top2_name}, {top2_conf:.1f}%) is clearly separated "
            f"by {gap:.1f} percentage points, confirming a decisive signal."
        )
    elif top2_name is not None:
        secondary = (
            f"The runner-up ({top2_name}, {top2_conf:.1f}%) is close "
            f"({gap:.1f} percentage points behind), so the visual cues partially "
            f"overlap between the two classes."
        )
    else:
        secondary = "A single dominant activation region was found; no competing focus."

    region_count = len(focus_regions)
    region_areas = ", ".join(
        f"{r['x']:.2f},{r['y']:.2f} (w{r['width']:.2f} h{r['height']:.2f})"
        for r in focus_regions[:3]
    )
    regions_analyzed = (
        f"{region_count} distinct activation region(s) above the importance "
        f"threshold were analyzed; coverage {coverage * 100:.0f}%: {region_areas}."
    )

    entropy = _distribution_entropy(probabilities)
    if entropy is not None:
        spread = "highly concentrated" if entropy < 1.0 else "spread out"
        certainty = (
            f"Probability mass is {spread} (entropy {entropy:.2f} nats) with "
            f"confidence {confidence:.1f}%."
        )
    else:
        certainty = f"Confidence reported by the model is {confidence:.1f}%."

    if top2_name is not None and gap < config.top2_ambiguity_gap_pct:
        ambiguity = (
            f"Potential ambiguity: {top2_name} remains a close alternative "
            f"({top2_conf:.1f}%), which lowers certainty."
        )
    else:
        ambiguity = "No significant ambiguity: the top prediction is clearly separated from alternatives."

    if multiple_subjects:
        ambiguity += " Multiple strong activation clusters were found, suggesting more than one subject."

    return {
        "primary_evidence": primary,
        "secondary_evidence": secondary,
        "regions_analyzed": regions_analyzed,
        "model_certainty": certainty,
        "potential_ambiguity": ambiguity,
    }


def _build_explanation_text(
    confidence: float,
    insights: dict[str, str],
    reasons: list[str],
    multiple_subjects: bool,
    config: ExplanationConfig,
) -> str:
    label = _certainty_label(confidence)
    low = confidence < config.low_confidence_threshold_pct
    if low:
        text = (
            f"Low Confidence Prediction. The model is {label} ({confidence:.1f}%). "
            f"Possible reasons: {', '.join(reasons) if reasons else 'none could be measured'}."
        )
    else:
        text = (
            f"The model is {label} ({confidence:.1f}%) because the strongest "
            f"activations align with a clearly localized subject region: "
            f"{insights['primary_evidence']}"
        )
        text += " " + insights["secondary_evidence"]
        text += " " + insights["potential_ambiguity"]
    if multiple_subjects:
        text += " Multiple subjects detected. Prediction may be unreliable."
    return text


def _derive_low_confidence_reasons(
    image: Image.Image,
    heatmap: np.ndarray,
    bbox: dict[str, float],
    multiple_subjects: bool,
    config: ExplanationConfig,
) -> list[str]:
    reasons: list[str] = []
    try:
        if blur_score(image) < config.blur_threshold:
            reasons.append("blurry image")
    except Exception as exc:
        logger.debug("Blur measurement failed: %s", exc)
    try:
        brightness = mean_brightness(image)
        if brightness < config.dark_threshold or brightness > config.bright_threshold:
            reasons.append("poor lighting")
    except Exception as exc:
        logger.debug("Brightness measurement failed: %s", exc)
    if bbox["width"] * bbox["height"] < 0.12:
        reasons.append("unusual pose or partial occlusion")
    if edge_activation_ratio(heatmap) > 0.35:
        reasons.append("background distraction")
    if multiple_subjects:
        reasons.append("multiple animals in frame")
    return reasons


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class ExplanationEngine:
    """Thread-safe explainer bound to a loaded ``ModelManager``.

    Construction is cheap; the CAM method is created lazily on first
    use. ``generate_explanation`` is safe to call from concurrent
    FastAPI requests: gradient passes are serialized per engine, while
    rendering is pure and lock-free.
    """

    def __init__(
        self,
        config: ExplanationConfig | None = None,
        manager: ModelManager | None = None,
    ) -> None:
        self._config = config or ExplanationConfig()
        self._manager = manager or ModelManager.get_instance()
        self._manager.load()
        backend = self._manager.backend
        self._model = getattr(backend, "model", None)
        if self._model is None:
            raise ExplainabilityError(
                "The active backend does not expose a PyTorch module; "
                "Grad-CAM requires the PyTorch backend."
            )
        self._device = self._manager.device
        self._method_lock = threading.Lock()
        self._explainer: Any = None
        self._explainer_target: str | None = None

    @property
    def config(self) -> ExplanationConfig:
        return self._config

    @property
    def manager(self) -> ModelManager:
        return self._manager

    def _get_explainer(self) -> Any:
        with self._method_lock:
            if self._explainer is None:
                self._explainer = create_explainer(
                    self._config.method, self._model, target_layer=self._config.target_layer
                )
                self._explainer_target = getattr(self._explainer, "_target_layer_name", None)
                logger.info(
                    "Grad-CAM initialized (method=%s, target='%s')",
                    self._config.method, self._explainer_target,
                )
            return self._explainer

    def _resolve_class_index(
        self, predicted_class: str, probabilities: dict[str, float] | None
    ) -> int:
        names = self._manager.class_names
        if predicted_class in names:
            return names.index(predicted_class)
        if probabilities:
            ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
            if ranked and ranked[0][0] in names:
                return names.index(ranked[0][0])
        return 0

    def generate_explanation(
        self,
        image: Any,
        prediction: PredictionResult | None = None,
        class_idx: int | None = None,
    ) -> ExplanationResult:
        """Generate a full explanation for ``image``.

        ``prediction`` is a ``PredictionResult`` from the inference
        engine; when omitted, the engine runs the prediction itself.
        Passing it avoids a redundant forward pass.
        """
        request_id = uuid.uuid4().hex[:12]
        logger.info("Generating explanation request_id=%s method=%s", request_id, self._config.method)
        timings: dict[str, float] = {}
        total_timer = Timer().start()

        if prediction is None:
            prediction = self._manager.predict(image)
        if not isinstance(prediction, PredictionResult):
            raise InferenceError("'prediction' must be a PredictionResult or None")

        confidence = float(prediction.confidence)
        predicted_class = str(prediction.predicted_class)
        probabilities = getattr(prediction, "probabilities", None) or {}
        if class_idx is None:
            class_idx = self._resolve_class_index(predicted_class, probabilities)

        with timed_section(timings, "preprocessing"):
            original = self._manager.decode_image(image)
            tensor = self._manager.preprocess(image)

        cam_output = self._get_explainer().generate(tensor, class_idx)
        timings["forward_pass"] = cam_output.forward_ms
        timings["gradient_computation"] = cam_output.backward_ms
        raw_gradcam = cam_output.raw_cam

        with timed_section(timings, "heatmap_generation"):
            heatmap_norm = normalize_map(raw_gradcam)
            bbox = estimate_bbox(heatmap_norm, self._config.region_threshold)
            focus_regions = detect_focus_regions(
                heatmap_norm,
                top_k=self._config.focus_regions_top_k,
                min_importance=self._config.focus_min_importance,
                threshold=self._config.region_threshold,
            )
            multiple_subjects = detect_multiple_subjects(
                focus_regions,
                min_importance=self._config.multiple_subject_min_importance,
                max_iou=self._config.multiple_subject_max_iou,
            )
            reasons = _derive_low_confidence_reasons(
                original, heatmap_norm, bbox, multiple_subjects, self._config
            )
            insights = _build_insights(
                confidence, probabilities, heatmap_norm, bbox, focus_regions,
                multiple_subjects, self._config,
            )
            low_confidence = confidence < self._config.low_confidence_threshold_pct
            explanation_text = _build_explanation_text(
                confidence, insights,
                reasons if low_confidence else [],
                multiple_subjects, self._config,
            )

        with timed_section(timings, "overlay_rendering"):
            render_size = _render_size(original.size, self._config)
            heatmap_image = render_heatmap(
                heatmap_norm, render_size, colormap=self._config.colormap
            )
            if self._config.heatmap_scale != 1.0:
                scaled = (round(render_size[0] * self._config.heatmap_scale),
                          round(render_size[1] * self._config.heatmap_scale))
                heatmap_image = heatmap_image.resize(scaled, resample=Image.Resampling.LANCZOS)
            overlay_target = original.resize(render_size, resample=Image.Resampling.LANCZOS)
            heatmap_aligned = heatmap_image.resize(render_size, resample=Image.Resampling.LANCZOS)
            overlay = blend_overlay(overlay_target, heatmap_aligned, self._config.alpha)
            comparison = compose_side_by_side(
                overlay_target, heatmap_aligned, overlay
            ) if self._config.side_by_side else overlay

        inference_time = round(total_timer.elapsed_ms(), 2)
        timings["total"] = inference_time
        multiple_subjects_message = (
            "Multiple subjects detected. Prediction may be unreliable."
            if multiple_subjects else ""
        )
        result = ExplanationResult(
            predicted_class=predicted_class,
            confidence=confidence,
            recognized=prediction.recognized,
            heatmap=heatmap_image,
            overlay_image=overlay,
            original_image=original,
            side_by_side=comparison,
            raw_gradcam=raw_gradcam,
            bounding_box=bbox,
            focus_regions=focus_regions,
            explanation_text=explanation_text,
            insights=insights,
            low_confidence=low_confidence,
            low_confidence_reasons=reasons if low_confidence else [],
            multiple_subjects=multiple_subjects,
            multiple_subjects_message=multiple_subjects_message,
            timings=timings,
            inference_time=inference_time,
            method=self._config.method,
            target_layer=cam_output.target_layer,
            model_name=getattr(prediction.metadata, "model_name", ""),
            image_size=tuple(render_size),
            device=str(self._device),
            request_id=request_id,
        )
        logger.info(
            "Explanation completed request_id=%s class=%s conf=%.2f%% total=%.2fms",
            request_id, predicted_class, confidence, inference_time,
        )
        return result

    def close(self) -> None:
        explainer = self._explainer
        self._explainer = None
        if explainer is not None:
            explainer.close()
        logger.info("Explanation engine closed")


def _render_size(original_size: tuple[int, int], config: ExplanationConfig) -> tuple[int, int]:
    width, height = original_size
    scale = min(1.0, config.max_render_side / max(width, height)) if max(width, height) else 1.0
    return (max(1, round(width * scale)), max(1, round(height * scale)))


# ---------------------------------------------------------------------------
# Module-level convenience API (singleton engine, like the inference engine)
# ---------------------------------------------------------------------------

_ENGINE_LOCK = threading.Lock()
_ENGINE: ExplanationEngine | None = None


def get_engine(config: ExplanationConfig | None = None) -> ExplanationEngine:
    """Return the process-wide engine, creating it on first use."""
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = ExplanationEngine(config=config)
        return _ENGINE


def clear_engine() -> None:
    """Close and drop the singleton engine (test / reload utility)."""
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is not None:
            _ENGINE.close()
            _ENGINE = None


def generate_explanation(
    image: Any,
    prediction: PredictionResult | None = None,
    class_idx: int | None = None,
) -> ExplanationResult:
    """Convenience wrapper around the singleton engine."""
    return get_engine().generate_explanation(image, prediction=prediction, class_idx=class_idx)


__all__ = [
    "ExplanationConfig",
    "ExplanationEngine",
    "ExplanationResult",
    "clear_engine",
    "generate_explanation",
    "get_engine",
]
