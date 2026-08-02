"""Inference engine — production-grade prediction stack.

Single source of truth for every prediction path in the project
(FastAPI, CLI, batch jobs, explainability).  Public API:

* :class:`InferencePredictor` — single-image and batched prediction
* :class:`BatchPredictor`        — folder / path list / export CSV+JSON
* :class:`ModelLoader`           — singleton, lazy, backend-agnostic model host
* :class:`PreprocessingPipeline` — strict decode + resize + normalize
* :class:`TemperatureScaler` / :class:`ConfidenceCalibrator` — calibration
* :func:`benchmark` / :func:`save_benchmark` — latency + memory profiling
"""

from app.services.inference.batch import BatchPredictor
from app.services.inference.benchmark import BenchmarkResult, benchmark, save_benchmark
from app.services.inference.cache import InferenceCache
from app.services.inference.confidence import ConfidenceCalibrator, TemperatureScaler
from app.services.inference.exceptions import (
    BackendNotAvailable,
    BatchPredictionError,
    CalibrationError,
    CheckpointError,
    InferenceError,
    InvalidImage,
    ModelNotLoaded,
    PredictionError,
    UnsupportedFormat,
)
from app.services.inference.metadata import BreedMetadataProvider
from app.services.inference.model_loader import InferenceConfig, ModelLoader
from app.services.inference.postprocessing import (
    probability_map,
    softmax,
    top_k_predictions,
)
from app.services.inference.predictor import InferencePredictor
from app.services.inference.preprocessing import (
    PreprocessedImage,
    PreprocessingConfig,
    PreprocessingPipeline,
)
from app.services.inference.schemas import BatchResult, BreedInfo, PredictionResult, TopPrediction

__all__ = [
    "BackendNotAvailable",
    "BatchPredictor",
    "BatchPredictionError",
    "BatchResult",
    "BenchmarkResult",
    "BreedInfo",
    "BreedMetadataProvider",
    "CalibrationError",
    "CheckpointError",
    "ConfidenceCalibrator",
    "InferenceCache",
    "InferenceConfig",
    "InferenceError",
    "InferencePredictor",
    "InvalidImage",
    "ModelLoader",
    "ModelNotLoaded",
    "PredictionError",
    "PredictionResult",
    "PreprocessedImage",
    "PreprocessingConfig",
    "PreprocessingPipeline",
    "TemperatureScaler",
    "TopPrediction",
    "UnsupportedFormat",
    "benchmark",
    "probability_map",
    "save_benchmark",
    "softmax",
    "top_k_predictions",
]
