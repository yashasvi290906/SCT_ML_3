"""Production-ready inference engine for the Oxford Pets classifier.

Architecture
------------
The engine is built around three replaceable seams so that future
extensions (ONNX, TensorRT, quantized models, ensembles, test-time
augmentation, Grad-CAM) slot in without rewriting the prediction flow:

* ``Preprocessor``   -- turns a decoded ``PIL.Image`` into a model-ready
  tensor. The default implementation reuses the exact validation
  transform chain from ``ml.pytorch.dataset`` (the single source of
  truth), so inference statistics match training/validation bit for bit.
* ``ModelBackend``   -- owns the weights and performs the forward pass.
  ``PyTorchBackend`` loads the trained checkpoint; ONNX/TensorRT/
  quantized/ensemble variants implement the same protocol and are
  registered by name in the backend registry.
* ``Postprocessor``  -- converts raw logits into probabilities. The
  default ``SoftmaxPostprocessor`` applies ``softmax`` under
  ``torch.no_grad()``; a TTA-aware postprocessor can average multiple
  forwarded views.

``ModelManager`` is a process-wide singleton: the checkpoint is loaded
exactly once, verified, moved to the best available device (CUDA when
present, otherwise CPU), and warmed up with a dummy forward pass at
startup. ``predict`` / ``predict_batch`` are thread-safe and can be
called directly from FastAPI (sync endpoints, async endpoints via
``run_in_executor``), a batch endpoint, or a CLI.

Weights selection
-----------------
The reported ``best_val_acc`` (0.9519) was measured on EMA-smoothed
weights: training applies the EMA shadow before every validation pass.
``ModelManager`` therefore restores the EMA shadow by default (with a
deterministic fallback to the raw ``model_state_dict``) so production
accuracy matches the recorded number. Set ``use_ema=False`` to use raw
weights.

Input contract
--------------
Accepted sources: ``bytes``, ``bytearray``/``memoryview``, ``str``/
``Path``, ``PIL.Image`` and ``numpy.ndarray`` (uint8, ``HxW``, ``HxWx1``,
``HxWx3`` RGB, ``HxWx4`` RGBA). Decoded images are converted to RGB and
validated (format whitelist, zero-byte / corrupt / undersized /
oversized). EXIF orientation is intentionally not applied because the
training pipeline reads images with ``cv2.imread`` which ignores it;
applying it would silently diverge from the training distribution.
"""

from __future__ import annotations

import io
import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError

from ml.pytorch.config import config as training_config
from ml.pytorch.dataset import _build_val_test_transform
from ml.pytorch.model import build_model

logger = logging.getLogger("ml.pytorch.inference")

DEFAULT_MODEL_VERSION = "1.0.0"

_SUPPORTED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class InferenceError(RuntimeError):
    """Base class for all errors raised by the inference engine."""


class ModelNotLoadedError(InferenceError):
    """Raised when a prediction is attempted before the model is loaded."""


class CheckpointNotFoundError(InferenceError):
    """Raised when the checkpoint file does not exist."""


class CorruptedCheckpointError(InferenceError):
    """Raised when a checkpoint cannot be read or does not match the model."""


class PredictionFailedError(InferenceError):
    """Raised when the model forward pass fails."""


class InvalidImageError(InferenceError):
    """Base class for image validation failures."""


class UnsupportedFormatError(InvalidImageError):
    """Raised when the image format is not in the supported whitelist."""


class CorruptedImageError(InvalidImageError):
    """Raised when the image bytes cannot be decoded."""


class ImageNotFoundError(InvalidImageError):
    """Raised when the image file does not exist on disk."""


class ImageTooSmallError(InvalidImageError):
    """Raised when the shortest image side is below the minimum."""


class ImageTooLargeError(InvalidImageError):
    """Raised when the image exceeds the maximum dimension or pixel count."""


# ---------------------------------------------------------------------------
# Result schemas
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TopPrediction:
    """A single ranked prediction with its probability as a percentage."""

    class_name: str
    confidence: float
    rank: int


@dataclass(frozen=True)
class TimingBreakdown:
    """Wall-clock breakdown of a prediction, in milliseconds."""

    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float


@dataclass(frozen=True)
class ModelMetadata:
    """Immutable facts about the loaded model and checkpoint."""

    model_name: str
    model_version: str
    num_classes: int
    image_size: tuple[int, int]
    checkpoint_path: str
    checkpoint_epoch: int | None
    checkpoint_stage: int | None
    best_val_acc: float | None
    val_acc: float | None
    training_timestamp: str | None
    device: str
    backend: str
    ema_weights: bool


@dataclass(frozen=True)
class PredictionResult:
    """Full outcome of a single prediction."""

    predicted_class: str
    confidence: float
    recognized: bool
    top5_predictions: tuple[TopPrediction, ...]
    probabilities: dict[str, float]
    timing: TimingBreakdown
    inference_time: float
    model_name: str
    image_size: tuple[int, int]
    device: str
    request_id: str
    metadata: ModelMetadata


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InferenceConfig:
    """Runtime configuration for the inference engine."""

    checkpoint_path: str | Path = "ml/pytorch/checkpoints/best_model.pth"
    metadata_path: str | Path = "ml/pytorch/checkpoints/training_metadata.json"
    class_names_path: str | Path = "datasets/processed/feature_metadata.json"
    device: str = "auto"
    use_ema: bool = True
    warmup: bool = True
    top_k: int = 5
    recognized_threshold_pct: float = 50.0
    min_side_px: int = 32
    max_side_px: int = 4096
    max_pixels: int = 25_000_000
    supported_formats: tuple[str, ...] = ("JPEG", "PNG", "WEBP")
    backend_name: str = "pytorch"
    model_name: str | None = None
    num_classes: int | None = None
    backend_factory: Callable[[InferenceConfig, torch.device], ModelBackend] | None = None
    preprocessor: Preprocessor | None = None
    postprocessor: Postprocessor | None = None


# ---------------------------------------------------------------------------
# Extension seams (Protocols)
# ---------------------------------------------------------------------------

class Preprocessor(Protocol):
    """Turns a decoded RGB ``PIL.Image`` into a model-ready tensor."""

    @property
    def input_size(self) -> tuple[int, int]: ...

    def preprocess(self, image: Image.Image) -> torch.Tensor: ...


class Postprocessor(Protocol):
    """Turns raw model logits into a probability matrix."""

    def postprocess(self, logits: torch.Tensor) -> np.ndarray: ...


class ModelBackend(Protocol):
    """Owns a model and executes forward passes."""

    name: str
    device: torch.device

    def load(self) -> BackendInfo: ...

    def forward(self, batch: torch.Tensor) -> torch.Tensor: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class BackendInfo:
    """Facts a backend discovers while loading (used for metadata)."""

    model_name: str
    num_classes: int
    checkpoint_epoch: int | None = None
    checkpoint_stage: int | None = None
    best_val_acc: float | None = None
    val_acc: float | None = None
    training_config: dict[str, Any] | None = None
    ema_weights: bool = False
    backend: str = "pytorch"


# ---------------------------------------------------------------------------
# Path / device helpers
# ---------------------------------------------------------------------------

def _resolve_path(path: str | Path) -> Path:
    """Resolve relative paths against the backend root directory."""
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = Path(__file__).resolve().parents[2] / resolved
    return resolved


def _resolve_device(spec: str) -> torch.device:
    if spec in ("auto", ""):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


# ---------------------------------------------------------------------------
# Default implementations
# ---------------------------------------------------------------------------

class ValidationTransformPreprocessor:
    """Preprocessor that reuses the exact validation transform chain.

    The transform is imported from ``ml.pytorch.dataset`` so inference
    and validation statistics stay identical by construction.
    """

    def __init__(self) -> None:
        self._transform = _build_val_test_transform()
        self._size = training_config.image_size

    @property
    def input_size(self) -> tuple[int, int]:
        return self._size

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self._transform(np.asarray(image))


class SoftmaxPostprocessor:
    """Converts logits to probabilities with ``torch.softmax``."""

    def postprocess(self, logits: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            probs = torch.softmax(logits.float(), dim=1)
        return probs.cpu().numpy()


class PyTorchBackend:
    """Loads the trained PyTorch checkpoint and runs the forward pass.

    ``torch.no_grad()`` and ``model.eval()`` are enforced on every call,
    so no caller can accidentally leak gradients or toggle training mode.
    """

    name = "pytorch"

    def __init__(self, cfg: InferenceConfig, device: torch.device) -> None:
        self._cfg = cfg
        self.device = device
        self._model: nn.Module | None = None

    def load(self) -> BackendInfo:
        path = _resolve_path(self._cfg.checkpoint_path)
        if not path.exists():
            raise CheckpointNotFoundError(f"Checkpoint not found: {path}")

        try:
            checkpoint = torch.load(str(path), map_location=self.device, weights_only=False)
        except Exception as exc:
            raise CorruptedCheckpointError(f"Could not read checkpoint {path}: {exc}") from exc

        state_dict = checkpoint.get("model_state_dict")
        if state_dict is None:
            raise CorruptedCheckpointError(f"Checkpoint {path} is missing 'model_state_dict'")

        training_cfg = checkpoint.get("config") or {}
        model_name = (
            self._cfg.model_name
            or training_cfg.get("model_name")
            or training_config.model_name
        )
        num_classes = (
            self._cfg.num_classes
            or training_cfg.get("num_classes")
            or training_config.num_classes
        )

        model = build_model(model_name=model_name).to(self.device)

        ema_weights = False
        if self._cfg.use_ema:
            ema = checkpoint.get("ema")
            shadow = ema.get("shadow") if isinstance(ema, dict) else None
            if shadow:
                blended = dict(state_dict)
                applied = 0
                for name, tensor in shadow.items():
                    if name in blended and tuple(blended[name].shape) == tuple(tensor.shape):
                        blended[name] = tensor
                        applied += 1
                if applied:
                    model.load_state_dict(blended, strict=True)
                    ema_weights = True
                else:
                    logger.warning(
                        "EMA shadow does not match '%s' weights; using raw weights",
                        model_name,
                    )
        if not ema_weights:
            try:
                model.load_state_dict(state_dict, strict=True)
            except Exception as exc:
                raise CorruptedCheckpointError(
                    f"Checkpoint {path} does not match the '{model_name}' architecture: {exc}"
                ) from exc

        model.eval()
        self._model = model

        info = BackendInfo(
            model_name=model_name,
            num_classes=num_classes,
            checkpoint_epoch=checkpoint.get("epoch"),
            checkpoint_stage=checkpoint.get("stage"),
            best_val_acc=checkpoint.get("best_val_acc"),
            val_acc=checkpoint.get("val_acc"),
            training_config=dict(training_cfg),
            ema_weights=ema_weights,
            backend=self.name,
        )
        del checkpoint
        logger.info(
            "Loaded checkpoint %s (epoch=%s stage=%s, ema=%s) on %s",
            path, info.checkpoint_epoch, info.checkpoint_stage, ema_weights, self.device,
        )
        return info

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        if self._model is None:
            raise ModelNotLoadedError("Model not loaded; call load() first")
        try:
            with torch.no_grad():
                return self._model(batch)
        except Exception as exc:
            raise PredictionFailedError(f"Forward pass failed: {exc}") from exc

    @property
    def model(self) -> nn.Module | None:
        """The underlying ``nn.Module`` (used by the explainability engine)."""
        return self._model

    def close(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


class EnsembleBackend:
    """Averaging backend over several models (ensembles / A-B testing).

    Each member backend is loaded independently and its softmax
    distribution is averaged; log-probabilities are returned so the
    standard postprocessor keeps working unchanged.
    """

    name = "ensemble"

    def __init__(self, cfg: InferenceConfig, device: torch.device, members: list[ModelBackend]) -> None:
        self._cfg = cfg
        self.device = device
        self._members = members

    @property
    def members(self) -> list[ModelBackend]:
        return list(self._members)

    def load(self) -> BackendInfo:
        infos = [member.load() for member in self._members]
        primary = infos[0]
        return BackendInfo(
            model_name="+".join(info.model_name for info in infos),
            num_classes=primary.num_classes,
            checkpoint_epoch=primary.checkpoint_epoch,
            checkpoint_stage=primary.checkpoint_stage,
            best_val_acc=primary.best_val_acc,
            val_acc=primary.val_acc,
            training_config=primary.training_config,
            ema_weights=primary.ema_weights,
            backend=self.name,
        )

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        distributions = [
            torch.softmax(member.forward(batch).float(), dim=1) for member in self._members
        ]
        mean_probs = torch.stack(distributions, dim=0).mean(dim=0)
        return torch.log(mean_probs + 1e-12)

    def close(self) -> None:
        for member in self._members:
            member.close()


# ---------------------------------------------------------------------------
# Backend registry (ONNX / TensorRT / quantized / ensemble slot in here)
# ---------------------------------------------------------------------------

_BACKEND_REGISTRY: dict[str, Callable[[InferenceConfig, torch.device], ModelBackend]] = {}


def register_backend(
    name: str,
    factory: Callable[[InferenceConfig, torch.device], ModelBackend],
) -> None:
    """Register a named backend factory (e.g. ``"onnx"``, ``"tensorrt"``)."""
    _BACKEND_REGISTRY[name] = factory


def _default_backend_factory(cfg: InferenceConfig, device: torch.device) -> ModelBackend:
    factory = _BACKEND_REGISTRY.get(cfg.backend_name)
    if factory is None:
        raise InferenceError(
            f"Unknown backend '{cfg.backend_name}'. "
            f"Registered backends: {sorted(_BACKEND_REGISTRY)}"
        )
    return factory(cfg, device)


register_backend("pytorch", PyTorchBackend)


# ---------------------------------------------------------------------------
# Model manager (singleton)
# ---------------------------------------------------------------------------

class ModelManager:
    """Process-wide singleton that owns the loaded model.

    Usage::

        manager = ModelManager.get_instance()
        manager.load().warmup()
        result = manager.predict(image)          # PredictionResult

    The singleton guarantees the checkpoint is loaded exactly once per
    process. ``predict`` / ``predict_batch`` are thread-safe (each
    forward pass is independent under ``no_grad``). For A/B testing,
    register named versions with ``register_version`` and pass
    ``version=...`` to ``predict``.
    """

    _instance: ModelManager | None = None
    _instance_lock = threading.Lock()
    _versions: dict[str, ModelManager] = {}
    _versions_lock = threading.Lock()

    def __init__(
        self,
        cfg: InferenceConfig | None = None,
    ) -> None:
        self._cfg = cfg or InferenceConfig()
        self._device = _resolve_device(self._cfg.device)
        self._load_lock = threading.RLock()
        self._loaded = False
        self._warmed = False
        self._backend: ModelBackend | None = None
        self._info: BackendInfo | None = None
        self._metadata: ModelMetadata | None = None
        self._class_names: list[str] = []
        factory = self._cfg.backend_factory or _default_backend_factory
        self._backend_factory = factory
        self._preprocessor = self._cfg.preprocessor or ValidationTransformPreprocessor()
        self._postprocessor = self._cfg.postprocessor or SoftmaxPostprocessor()

    # -- Singleton plumbing ------------------------------------------------

    @classmethod
    def get_instance(cls, cfg: InferenceConfig | None = None) -> ModelManager:
        """Return the process-wide singleton, creating it on first use."""
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls(cfg)
            return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Close and drop the singleton (test / hot-reload utility)."""
        with cls._instance_lock:
            if cls._instance is not None:
                cls._instance.close()
                cls._instance = None

    @classmethod
    def register_version(cls, name: str, cfg: InferenceConfig) -> ModelManager:
        """Register an independently configured model version for A/B testing."""
        with cls._versions_lock:
            if name in cls._versions:
                raise InferenceError(f"Model version '{name}' is already registered")
            manager = cls(cfg)
            cls._versions[name] = manager
            return manager

    @classmethod
    def get_version(cls, name: str) -> ModelManager | None:
        with cls._versions_lock:
            return cls._versions.get(name)

    @classmethod
    def close_all(cls) -> None:
        """Close every versioned manager and the singleton."""
        with cls._versions_lock:
            for manager in cls._versions.values():
                manager.close()
            cls._versions.clear()
        cls.reset()

    # -- Loading -----------------------------------------------------------

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def class_names(self) -> list[str]:
        return list(self._class_names)

    @property
    def metadata(self) -> ModelMetadata | None:
        return self._metadata

    @property
    def backend(self) -> ModelBackend | None:
        return self._backend

    def load(self) -> ModelManager:
        """Load the checkpoint exactly once; idempotent and thread-safe."""
        if self._loaded:
            return self
        with self._load_lock:
            if self._loaded:
                return self
            self._backend = self._backend_factory(self._cfg, self._device)
            self._info = self._backend.load()
            self._class_names = self._load_class_names(self._info.num_classes)
            self._metadata = self._build_metadata()
            self._loaded = True
            logger.info(
                "ModelManager ready: %s (%d classes) on %s",
                self._info.model_name, self._info.num_classes, self._device,
            )
            if self._cfg.warmup:
                self.warmup()
            return self

    def warmup(self) -> None:
        """Run one dummy forward pass to settle lazy initialization."""
        self.load()
        if self._warmed:
            return
        size = self._preprocessor.input_size
        dummy = Image.fromarray(np.zeros((size[1], size[0], 3), dtype=np.uint8))
        tensor = self._preprocessor.preprocess(dummy).unsqueeze(0).to(self._device)
        self._backend.forward(tensor)
        self._warmed = True
        logger.info("Warmup complete on %s", self._device)

    def close(self) -> None:
        """Release the model and any CUDA memory."""
        with self._load_lock:
            if self._backend is not None:
                self._backend.close()
                self._backend = None
            self._loaded = False
            self._warmed = False
            self._info = None
            self._metadata = None

    # -- Preprocessing -----------------------------------------------------

    def preprocess(self, source: Any) -> torch.Tensor:
        """Validate an input and return the model-ready tensor on-device."""
        self.load()
        image = self._load_image(source)
        tensor = self._preprocessor.preprocess(image)
        return tensor.to(self._device)

    def decode_image(self, source: Any) -> Image.Image:
        """Validate and decode an input into an RGB ``PIL.Image``.

        Public so downstream layers (e.g. explainability) can run
        pixel-level analysis on the exact same decoded image the model
        sees, with the same validation guarantees.
        """
        self.load()
        return self._load_image(source)

    # -- Prediction --------------------------------------------------------

    def predict(
        self,
        image: Any,
        top_k: int | None = None,
        version: str | None = None,
    ) -> PredictionResult:
        """Predict a single image and return a rich ``PredictionResult``."""
        if version is not None:
            manager = self.get_version(version)
            if manager is None:
                raise InferenceError(f"Unknown model version: '{version}'")
            return manager.predict(image, top_k=top_k)
        self.load()
        start = time.perf_counter()
        tensor = self.preprocess(image)
        pre_end = time.perf_counter()
        logits = self._backend.forward(tensor.unsqueeze(0))
        inf_end = time.perf_counter()
        probs = self._postprocessor.postprocess(logits)
        result = self._compose_result(probs[0], top_k, start, pre_end, inf_end)
        logger.debug(
            "Prediction request_id=%s class=%s confidence=%.2f%% total=%.2fms",
            result.request_id, result.predicted_class, result.confidence,
            result.inference_time,
        )
        return result

    def predict_batch(
        self,
        images: list[Any],
        top_k: int | None = None,
        version: str | None = None,
    ) -> list[PredictionResult]:
        """Predict multiple images with a single forward pass.

        All images are validated and preprocessed first; the batch is
        stacked and passed through the model once. Timing fields report
        the batch-level breakdown for every entry.
        """
        if version is not None:
            manager = self.get_version(version)
            if manager is None:
                raise InferenceError(f"Unknown model version: '{version}'")
            return manager.predict_batch(images, top_k=top_k)
        if not images:
            return []
        self.load()
        start = time.perf_counter()
        tensors = [self.preprocess(image) for image in images]
        batch = torch.stack(tensors, dim=0).to(self._device)
        pre_end = time.perf_counter()
        logits = self._backend.forward(batch)
        inf_end = time.perf_counter()
        probs = self._postprocessor.postprocess(logits)
        post_end = time.perf_counter()
        timing = self._timing(start, pre_end, inf_end, post_end)
        return [
            self._compose_result(probs[i], top_k, timing=timing)
            for i in range(len(images))
        ]

    def predict_logits(self, tensor: torch.Tensor) -> torch.Tensor:
        """Raw forward pass for advanced use (Grad-CAM hooks, ablations)."""
        self.load()
        return self._backend.forward(tensor)

    # -- Internals ---------------------------------------------------------

    def _load_image(self, source: Any) -> Image.Image:
        if isinstance(source, Image.Image):
            image = source
            fmt = (image.format or "").upper()
        elif isinstance(source, (str, Path)):
            image, fmt = self._load_from_path(Path(source))
        elif isinstance(source, (bytes, bytearray, memoryview)):
            image, fmt = self._load_from_bytes(bytes(source))
        elif isinstance(source, np.ndarray):
            return self._from_ndarray(source)
        else:
            raise UnsupportedFormatError(
                f"Unsupported input type: {type(source).__name__}; "
                "expected bytes, path, PIL.Image or numpy.ndarray"
            )
        if fmt and fmt not in self._cfg.supported_formats:
            raise UnsupportedFormatError(
                f"Unsupported image format '{fmt}'; "
                f"supported: {', '.join(self._cfg.supported_formats)}"
            )
        self._check_dimensions(image.size)
        return image.convert("RGB")

    def _load_from_path(self, path: Path) -> tuple[Image.Image, str]:
        if path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
            raise UnsupportedFormatError(
                f"Unsupported file extension '{path.suffix}'; "
                f"supported: {', '.join(sorted(_SUPPORTED_EXTENSIONS))}"
            )
        if not path.exists():
            raise ImageNotFoundError(f"Image not found: {path}")
        if path.stat().st_size == 0:
            raise CorruptedImageError(f"Image file is empty: {path}")
        try:
            with Image.open(path) as image:
                image.load()
                return image, (image.format or "").upper()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise CorruptedImageError(f"Could not decode image {path}: {exc}") from exc

    def _load_from_bytes(self, data: bytes) -> tuple[Image.Image, str]:
        if not data:
            raise CorruptedImageError("Image data is empty")
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                return image, (image.format or "").upper()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise CorruptedImageError(f"Could not decode image data: {exc}") from exc

    def _from_ndarray(self, array: np.ndarray) -> Image.Image:
        if array.dtype != np.uint8:
            raise InvalidImageError(f"Expected uint8 image array, got dtype '{array.dtype}'")
        if array.ndim == 2:
            array = np.stack([array] * 3, axis=-1)
        elif array.ndim == 3:
            height, width, channels = array.shape
            if channels == 1:
                array = np.repeat(array, 3, axis=2)
            elif channels == 4:
                array = array[:, :, :3]
            elif channels != 3:
                raise InvalidImageError(
                    f"Expected 1, 3 or 4 channels, got {channels}"
                )
        else:
            raise InvalidImageError(
                f"Expected 2D or 3D array, got {array.ndim}D"
            )
        height, width = array.shape[:2]
        self._check_dimensions((width, height))
        return Image.fromarray(array).convert("RGB")

    def _check_dimensions(self, size: tuple[int, int]) -> None:
        width, height = size
        if min(width, height) < self._cfg.min_side_px:
            raise ImageTooSmallError(
                f"Image is too small: {width}x{height}; "
                f"minimum side is {self._cfg.min_side_px}px"
            )
        if max(width, height) > self._cfg.max_side_px or width * height > self._cfg.max_pixels:
            raise ImageTooLargeError(
                f"Image is too large: {width}x{height}; "
                f"max side {self._cfg.max_side_px}px / {self._cfg.max_pixels}px"
            )

    def _load_class_names(self, num_classes: int) -> list[str]:
        path = _resolve_path(self._cfg.class_names_path)
        names: list[str] = []
        if path.exists():
            try:
                with open(path, encoding="utf-8") as file:
                    names = list(json.load(file).get("breeds", []))
            except Exception as exc:
                logger.warning("Could not read class names from %s: %s", path, exc)
        if not names:
            logger.warning("Class names missing; using numbered names")
            names = [f"Class {index}" for index in range(num_classes)]
        if len(names) != num_classes:
            logger.warning(
                "Class name count (%d) differs from model classes (%d); adjusting",
                len(names), num_classes,
            )
            names = (names + [f"Class {index}" for index in range(len(names), num_classes)])[:num_classes]
        return names

    def _build_metadata(self) -> ModelMetadata:
        info = self._info
        if info is None:
            raise ModelNotLoadedError("Model not loaded; call load() first")
        image_size = training_config.image_size
        if info.training_config:
            size = info.training_config.get("image_size")
            if isinstance(size, (tuple, list)) and len(size) == 2:
                image_size = tuple(int(v) for v in size)
        meta = self._read_training_metadata()
        return ModelMetadata(
            model_name=info.model_name,
            model_version=str(meta.get("version", DEFAULT_MODEL_VERSION)),
            num_classes=info.num_classes,
            image_size=image_size,
            checkpoint_path=str(_resolve_path(self._cfg.checkpoint_path)),
            checkpoint_epoch=info.checkpoint_epoch,
            checkpoint_stage=info.checkpoint_stage,
            best_val_acc=info.best_val_acc,
            val_acc=info.val_acc,
            training_timestamp=meta.get("training_completed"),
            device=str(self._device),
            backend=info.backend,
            ema_weights=info.ema_weights,
        )

    def _read_training_metadata(self) -> dict[str, Any]:
        path = _resolve_path(self._cfg.metadata_path)
        if not path.exists():
            return {}
        try:
            with open(path, encoding="utf-8") as file:
                return dict(json.load(file))
        except Exception as exc:
            logger.warning("Could not read training metadata %s: %s", path, exc)
            return {}

    def _timing(
        self, start: float, pre_end: float, inf_end: float, post_end: float
    ) -> TimingBreakdown:
        return TimingBreakdown(
            preprocess_ms=round((pre_end - start) * 1000, 2),
            inference_ms=round((inf_end - pre_end) * 1000, 2),
            postprocess_ms=round((post_end - inf_end) * 1000, 2),
            total_ms=round((post_end - start) * 1000, 2),
        )

    def _compose_result(
        self,
        probabilities: np.ndarray,
        top_k: int | None,
        start: float | None = None,
        pre_end: float | None = None,
        inf_end: float | None = None,
        timing: TimingBreakdown | None = None,
    ) -> PredictionResult:
        if self._metadata is None:
            raise ModelNotLoadedError("Model not loaded; call load() first")
        limit = min(top_k or self._cfg.top_k, len(self._class_names))
        order = np.argsort(-probabilities)
        top_predictions = tuple(
            TopPrediction(
                class_name=self._class_names[int(index)],
                confidence=round(float(probabilities[index]) * 100.0, 2),
                rank=rank,
            )
            for rank, index in enumerate(order[:limit], start=1)
        )
        probability_map = {
            self._class_names[index]: round(float(probabilities[index]) * 100.0, 3)
            for index in range(len(self._class_names))
        }
        if timing is None:
            post_end = time.perf_counter()
            timing = self._timing(start, pre_end, inf_end, post_end)
        top_prediction = top_predictions[0]
        return PredictionResult(
            predicted_class=top_prediction.class_name,
            confidence=top_prediction.confidence,
            recognized=top_prediction.confidence >= self._cfg.recognized_threshold_pct,
            top5_predictions=top_predictions,
            probabilities=probability_map,
            timing=timing,
            inference_time=timing.total_ms,
            model_name=self._metadata.model_name,
            image_size=self._metadata.image_size,
            device=str(self._device),
            request_id=uuid.uuid4().hex[:12],
            metadata=self._metadata,
        )


# ---------------------------------------------------------------------------
# Module-level convenience API
# ---------------------------------------------------------------------------

def predict(image: Any, top_k: int = 5, version: str | None = None) -> PredictionResult:
    """Convenience wrapper: singleton ``ModelManager.predict``."""
    return ModelManager.get_instance().predict(image, top_k=top_k, version=version)


def get_model_metadata() -> ModelMetadata:
    """Return metadata for the loaded singleton model."""
    return ModelManager.get_instance().load().metadata


# ---------------------------------------------------------------------------
# Backward-compatible facade
# ---------------------------------------------------------------------------

class PyTorchInference:
    """Backward-compatible facade over ``ModelManager``.

    Keeps the historical contract: input is a BGR ``numpy.ndarray``
    (as produced by ``cv2.imread``) and the return value is the legacy
    ``(breed, probability, [(breed, probability), ...])`` tuple with
    probabilities in the 0-1 range.
    """

    def __init__(
        self,
        checkpoint_path: str | Path = "ml/pytorch/checkpoints/best_model.pth",
        class_names_path: str | Path = "datasets/processed/feature_metadata.json",
    ):
        cfg = InferenceConfig(
            checkpoint_path=str(checkpoint_path),
            class_names_path=class_names_path,
        )
        self.manager = ModelManager.get_instance(cfg)
        self.device = self.manager.device
        self._loaded = False

    def load(self) -> PyTorchInference:
        self.manager.load()
        self._loaded = True
        return self

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def class_names(self) -> list[str]:
        return self.manager.class_names

    def predict(self, image: np.ndarray) -> tuple[str, float, list[tuple[str, float]]]:
        if not self._loaded:
            self.load()
        rgb = image
        if isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3:
            rgb = image[:, :, ::-1].copy()
        result = self.manager.predict(rgb)
        top_k = [
            (entry.class_name, round(entry.confidence / 100.0, 4))
            for entry in result.top5_predictions
        ]
        return result.predicted_class, round(result.confidence / 100.0, 4), top_k

    def predict_top3(self, image: np.ndarray) -> tuple[str, float, list[tuple[str, float]]]:
        return self.predict(image)


__all__ = [
    "DEFAULT_MODEL_VERSION",
    "InferenceConfig",
    "InferenceError",
    "ModelNotLoadedError",
    "CheckpointNotFoundError",
    "CorruptedCheckpointError",
    "PredictionFailedError",
    "InvalidImageError",
    "UnsupportedFormatError",
    "CorruptedImageError",
    "ImageNotFoundError",
    "ImageTooSmallError",
    "ImageTooLargeError",
    "TopPrediction",
    "TimingBreakdown",
    "ModelMetadata",
    "PredictionResult",
    "BackendInfo",
    "Preprocessor",
    "Postprocessor",
    "ModelBackend",
    "ValidationTransformPreprocessor",
    "SoftmaxPostprocessor",
    "PyTorchBackend",
    "EnsembleBackend",
    "register_backend",
    "ModelManager",
    "predict",
    "get_model_metadata",
    "PyTorchInference",
]
