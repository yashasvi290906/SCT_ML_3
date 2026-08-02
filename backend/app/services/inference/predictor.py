"""InferencePredictor — the primary prediction API.

Every public method returns a strongly typed :class:`PredictionResult`.
The predictor wires together model loading, preprocessing, calibration,
postprocessing and metadata, and is the single code path used by FastAPI,
the CLI, batch jobs and evaluation scripts.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from app.services.inference.cache import InferenceCache
from app.services.inference.confidence import ConfidenceCalibrator
from app.services.inference.exceptions import (
    ModelNotLoaded,
    PredictionError,
)
from app.services.inference.metadata import BreedMetadataProvider
from app.services.inference.model_loader import InferenceConfig, ModelLoader
from app.services.inference.postprocessing import (
    probability_map,
    softmax,
    top_k_predictions,
)
from app.services.inference.preprocessing import (
    PreprocessedImage,
    PreprocessingConfig,
    PreprocessingPipeline,
)
from app.services.inference.schemas import PredictionResult
from app.services.inference.utils import (
    elapsed_ms,
    new_request_id,
)

logger = logging.getLogger(__name__)


class InferencePredictor:
    """Thread-safe, backend-agnostic predictor.

    Dependency injection: pass custom ``loader`` / ``preprocessing`` /
    ``calibrator`` instances for tests or special deployments.
    """

    def __init__(
        self,
        config: InferenceConfig | None = None,
        loader: ModelLoader | None = None,
        preprocessing: PreprocessingPipeline | None = None,
        calibrator: ConfidenceCalibrator | None = None,
        metadata_provider: BreedMetadataProvider | None = None,
        cache: InferenceCache | None = None,
        default_top_k: int = 3,
        include_breed_info: bool = False,
    ) -> None:
        self.config = config or InferenceConfig()
        self.loader = loader or ModelLoader(self.config)
        self.preprocessing = preprocessing or PreprocessingPipeline(
            PreprocessingConfig(
                image_size=tuple(self._ml_image_size()),
            )
        )
        self.calibrator = calibrator or ConfidenceCalibrator()
        self.metadata_provider = metadata_provider or BreedMetadataProvider()
        self.cache = cache or InferenceCache()
        self.default_top_k = default_top_k
        self.include_breed_info = include_breed_info

    def _ml_image_size(self) -> tuple[int, int]:
        try:
            from ml.pytorch.config import config as ml_config

            return tuple(ml_config.image_size)
        except Exception:
            return (380, 380)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    @property
    def loaded(self) -> bool:
        try:
            self.loader.load()
            return True
        except Exception:
            return False

    @property
    def device(self) -> str:
        return self.loader.device_str

    @property
    def backend(self) -> str:
        return self.loader.backend_name

    @property
    def model_name(self) -> str:
        return self.loader.model_name

    @property
    def version(self) -> str:
        return self.loader.version

    @property
    def class_names(self) -> list[str]:
        return self.loader.class_names

    def ensure_loaded(self) -> None:
        self.loader.load()

    # ------------------------------------------------------------------
    # Public prediction API
    # ------------------------------------------------------------------

    def predict(
        self,
        image: np.ndarray,
        color_order: str = "rgb",
        top_k: int | None = None,
        include_probs: bool = False,
        include_breed_info: bool | None = None,
        request_id: str | None = None,
    ) -> PredictionResult:
        """Predict from an RGB (or BGR) numpy uint8 array."""
        preprocessed = self.preprocessing.from_numpy(image, color_order=color_order)
        return self._predict_preprocessed(
            preprocessed, top_k, include_probs, include_breed_info, request_id,
        )

    def predict_from_path(
        self,
        path: str | Path,
        top_k: int | None = None,
        include_probs: bool = False,
        include_breed_info: bool | None = None,
        request_id: str | None = None,
    ) -> PredictionResult:
        preprocessed = self.preprocessing.from_path(path)
        return self._predict_preprocessed(
            preprocessed, top_k, include_probs, include_breed_info,
            request_id or new_request_id(),
        )

    def predict_from_bytes(
        self,
        data: bytes,
        top_k: int | None = None,
        include_probs: bool = False,
        include_breed_info: bool | None = None,
        request_id: str | None = None,
    ) -> PredictionResult:
        preprocessed = self.preprocessing.from_bytes(data)
        return self._predict_preprocessed(
            preprocessed, top_k, include_probs, include_breed_info, request_id,
        )

    def predict_from_numpy(
        self,
        array: np.ndarray,
        color_order: str = "rgb",
        top_k: int | None = None,
        include_probs: bool = False,
        include_breed_info: bool | None = None,
        request_id: str | None = None,
    ) -> PredictionResult:
        return self.predict(array, color_order, top_k, include_probs,
                            include_breed_info, request_id)

    def predict_from_pil(
        self,
        image: Image.Image,
        image_format: str | None = None,
        top_k: int | None = None,
        include_probs: bool = False,
        include_breed_info: bool | None = None,
        request_id: str | None = None,
    ) -> PredictionResult:
        preprocessed = self.preprocessing.from_pil(image, image_format)
        return self._predict_preprocessed(
            preprocessed, top_k, include_probs, include_breed_info, request_id,
        )

    def predict_topk(
        self,
        image: np.ndarray,
        k: int = 3,
        color_order: str = "rgb",
        include_breed_info: bool | None = None,
    ) -> PredictionResult:
        return self.predict(
            image, color_order=color_order, top_k=k,
            include_breed_info=include_breed_info,
        )

    # ------------------------------------------------------------------
    # Batch API (single forward per chunk)
    # ------------------------------------------------------------------

    def predict_batch(
        self,
        images: list[np.ndarray | Image.Image],
        color_order: str = "rgb",
        top_k: int | None = None,
        include_breed_info: bool | None = None,
        request_id: str | None = None,
    ) -> list[PredictionResult]:
        """Predict many images with one batched forward pass."""
        if not images:
            return []
        preprocessed: list[PreprocessedImage] = []
        for image in images:
            if isinstance(image, Image.Image):
                preprocessed.append(self.preprocessing.from_pil(image))
            else:
                preprocessed.append(self.preprocessing.from_numpy(image, color_order=color_order))
        return self.infer_preprocessed(preprocessed, top_k, include_breed_info, request_id)

    def infer_preprocessed(
        self,
        preprocessed: list[PreprocessedImage],
        top_k: int | None = None,
        include_breed_info: bool | None = None,
        request_id: str | None = None,
    ) -> list[PredictionResult]:
        """Batched forward over already-preprocessed images (no re-preprocessing)."""
        if not preprocessed:
            return []
        self.ensure_loaded()
        t0 = time.perf_counter()
        batch_tensor = torch.from_numpy(
            self.preprocessing.batch(preprocessed)
        ).float().to(self.loader.device_str)
        logits = self.loader.predict_logits(batch_tensor)
        batch_ms = elapsed_ms(t0)

        outputs: list[PredictionResult] = []
        per_image = batch_ms / max(1, len(preprocessed))
        for i, item in enumerate(preprocessed):
            calibrated = self.calibrator.calibrate(logits[i])
            outputs.append(self._assemble(
                calibrated.probs,
                preprocess_ms=0.0,
                inference_ms=per_image,
                postprocess_ms=0.0,
                top_k=top_k,
                include_probs=False,
                include_breed_info=include_breed_info,
                request_id=request_id or new_request_id(),
                original_size=item.original_size,
            ))
            outputs[-1].latency_ms = round(per_image, 2)
        return outputs

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _predict_preprocessed(
        self,
        preprocessed: PreprocessedImage,
        top_k: int | None,
        include_probs: bool,
        include_breed_info: bool | None,
        request_id: str | None,
    ) -> PredictionResult:
        self.ensure_loaded()
        request_id = request_id or new_request_id()
        t_total = time.perf_counter()

        t0 = time.perf_counter()
        tensor = torch.from_numpy(preprocessed.batched()).float().to(self.loader.device_str)
        preprocess_ms = elapsed_ms(t0)

        t0 = time.perf_counter()
        logits = self.loader.predict_logits(tensor)
        inference_ms = elapsed_ms(t0)

        t0 = time.perf_counter()
        calibrated = self.calibrator.calibrate(logits[0])
        probs = calibrated.probs
        result = self._assemble(
            probs,
            preprocess_ms=preprocess_ms,
            inference_ms=inference_ms,
            postprocess_ms=0.0,
            top_k=top_k,
            include_probs=include_probs,
            include_breed_info=include_breed_info,
            request_id=request_id,
            original_size=preprocessed.original_size,
        )
        result.postprocess_ms = elapsed_ms(t0)
        result.latency_ms = round(elapsed_ms(t_total), 2)
        return result

    def _assemble(
        self,
        probs: np.ndarray,
        preprocess_ms: float,
        inference_ms: float,
        postprocess_ms: float,
        top_k: int | None,
        include_probs: bool,
        include_breed_info: bool | None,
        request_id: str,
        original_size: tuple[int, int] | None,
    ) -> PredictionResult:
        class_names = self.class_names
        k = top_k or self.default_top_k
        topk = top_k_predictions(probs, class_names, k)
        calibrated_top = float(probs.max())
        unknown = calibrated_top < self.calibrator.unknown_threshold
        low_conf = calibrated_top < self.calibrator.warn_threshold

        breed_info = None
        if include_breed_info if include_breed_info is not None else self.include_breed_info:
            breed_info = self.metadata_provider.get_breed(topk[0].breed)

        result = PredictionResult(
            prediction=topk[0].breed,
            confidence=round(calibrated_top, 6),
            top3=topk[: max(1, k)],
            probabilities=probability_map(probs, class_names) if include_probs else None,
            latency_ms=0.0,
            preprocess_ms=round(preprocess_ms, 2),
            inference_ms=round(inference_ms, 2),
            postprocess_ms=round(postprocess_ms, 2),
            device=self.device,
            backend=self.backend,
            model=self.model_name,
            version=self.version,
            request_id=request_id,
            image_size=tuple(original_size) if original_size else None,
            unknown=unknown,
            low_confidence=low_conf,
            breed_info=breed_info,
        )
        logger.info(
            "Prediction request=%s image=%sx%s -> %s (%.2f%%) "
            "[pre=%.1fms infer=%.1fms post=%.1fms total=%.1fms device=%s backend=%s]",
            request_id,
            original_size[0] if original_size else "-",
            original_size[1] if original_size else "-",
            result.prediction, result.confidence * 100,
            result.preprocess_ms, result.inference_ms, result.postprocess_ms,
            result.latency_ms, self.device, self.backend,
        )
        return result
