"""Explainability package — Grad-CAM family for the PyTorch classifier.

Strategy pattern:
    CAMStrategy <- GradCAMStrategy / GradCAMPlusPlusStrategy / HiResCAMStrategy
    CAMFactory picks the strategy by name ("gradcam", "gradcam++", "hirescam").

Orchestration:
    ExplainabilityEngine  loads the model once and explains images, folders
    and the validation dataset, producing heatmaps, overlays, activation
    statistics, structured explanations and prediction cards.
"""

from app.services.explainability.base import (
    CAMStrategy,
    CamConfig,
    CamResult,
    ExplainOutput,
    resolve_target_layer,
)
from app.services.explainability.engine import (
    ExplainabilityEngine,
    PredictionExplanation,
)
from app.services.explainability.explanation import (
    ActivationStats,
    build_explanation,
    compute_activation_stats,
)
from app.services.explainability.factory import CAMFactory
from app.services.explainability.gradcam import GradCAMStrategy
from app.services.explainability.gradcamplusplus import GradCAMPlusPlusStrategy
from app.services.explainability.hirescam import HiResCAMStrategy
from app.services.explainability.utils import (
    COLORMAPS,
    ExplainabilityError,
    InvalidImageError,
)
from app.services.explainability.visualization import (
    colorize_heatmap,
    overlay_heatmap,
)

__all__ = [
    "CAMStrategy",
    "CamConfig",
    "CamResult",
    "ExplainOutput",
    "resolve_target_layer",
    "ExplainabilityEngine",
    "PredictionExplanation",
    "ActivationStats",
    "build_explanation",
    "compute_activation_stats",
    "CAMFactory",
    "GradCAMStrategy",
    "GradCAMPlusPlusStrategy",
    "HiResCAMStrategy",
    "COLORMAPS",
    "ExplainabilityError",
    "InvalidImageError",
    "colorize_heatmap",
    "overlay_heatmap",
]
