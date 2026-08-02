"""Model loader — singleton, lazy, thread-safe, backend-agnostic.

Supports three backends:

* ``pytorch``     — checkpoint via ``ml.pytorch.build_model``
* ``torchscript`` — ``torch.jit.load`` (traced/serialized module)
* ``onnx``        — ONNX Runtime session

TensorRT can be added later by registering a new backend in
``_BACKENDS`` without touching callers.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from app.core.config import settings
from app.services.inference.cache import InferenceCache
from app.services.inference.exceptions import (
    BackendNotAvailable,
    CheckpointError,
    ModelNotLoaded,
    PredictionError,
)
from app.services.inference.utils import SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)

SUPPORTED_BACKENDS = ("pytorch", "torchscript", "onnx")


def _cpu_concurrency() -> int:
    """Default inference concurrency: half the cores, at least 1."""
    return max(1, (os.cpu_count() or 1) // 2)


@dataclass
class InferenceConfig:
    """Configuration-driven loader settings."""

    checkpoint_path: str | Path = "ml/pytorch/checkpoints/best_model.pth"
    backend: str = "pytorch"
    device: str = "auto"                       # auto | cpu | cuda[:N]
    model_name: str = "efficientnet_b0"
    onnx_path: str | Path | None = None        # required for backend="onnx"
    torchscript_path: str | Path | None = None  # required for backend="torchscript"
    onnx_providers: list[str] = field(default_factory=list)  # empty = auto
    num_classes: int = 37
    class_names: list[str] | None = None       # overrides feature_metadata.json
    metadata_dir: str | Path = "ml/pytorch/checkpoints"
    input_size: int = 128                       # side length used by warmup

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


class _Backend:
    """Minimal backend contract."""

    name = "base"
    device = "cpu"

    def predict_logits(self, tensor: torch.Tensor) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        pass


class _PyTorchBackend(_Backend):
    name = "pytorch"

    def __init__(self, config: InferenceConfig, model_override: nn.Module | None) -> None:
        from ml.pytorch.config import config as ml_config
        from ml.pytorch.model import build_model

        # Bound torch's intra-op threads so concurrent requests (each with
        # its own forward pass) don't oversubscribe the CPU.
        torch.set_num_threads(
            settings.TORCH_NUM_THREADS or max(1, (os.cpu_count() or 1) // 2)
        )
        self.device = str(config.resolve_device())
        if model_override is not None:
            self.model = model_override
            self._from_override = True
        else:
            path = Path(config.checkpoint_path)
            if not path.is_file():
                raise CheckpointError(
                    f"Checkpoint not found: {path}. Train a model first or pass a valid path."
                )
            try:
                checkpoint = torch.load(
                    str(path), map_location=self.device, weights_only=True
                )
            except Exception as exc:
                raise CheckpointError(f"Failed to load checkpoint '{path}': {exc}") from exc
            if "model_state_dict" not in checkpoint:
                raise CheckpointError(
                    f"Checkpoint '{path}' is missing 'model_state_dict' key"
                )
            self.model = build_model(config.model_name)
            try:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            except Exception as exc:
                raise CheckpointError(f"State dict mismatch for '{path}': {exc}") from exc
            self._from_override = False
        self.model.to(self.device).eval()
        self._ml_config = ml_config  # keep reference for mean/std if needed

    def predict_logits(self, tensor: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            logits = self.model(tensor)
        return logits.detach().cpu().numpy()

    def close(self) -> None:
        self.model.cpu()


class _TorchScriptBackend(_Backend):
    name = "torchscript"

    def __init__(self, config: InferenceConfig, model_override: nn.Module | None = None) -> None:
        path = Path(config.torchscript_path or config.checkpoint_path)
        if not path.is_file():
            raise CheckpointError(f"TorchScript file not found: {path}")
        try:
            self.module = torch.jit.load(str(path), map_location=config.resolve_device())
        except Exception as exc:
            raise CheckpointError(f"Failed to load TorchScript '{path}': {exc}") from exc
        self.module.eval()
        self.device = str(config.resolve_device())

    def predict_logits(self, tensor: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            logits = self.module(tensor)
        return logits.detach().cpu().numpy()


class _OnnxBackend(_Backend):
    name = "onnx"

    def __init__(self, config: InferenceConfig, model_override: nn.Module | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise BackendNotAvailable(
                "ONNX backend requires 'onnxruntime'. Install it with: "
                "pip install onnxruntime"
            ) from exc
        path = Path(config.onnx_path or config.checkpoint_path)
        if not path.is_file():
            raise CheckpointError(f"ONNX model not found: {path}")
        if path.suffix.lower() != ".onnx":
            raise CheckpointError(f"File is not an .onnx model: {path}")

        providers = config.onnx_providers or _auto_onnx_providers()
        try:
            self.session = ort.InferenceSession(str(path), providers=providers)
        except Exception as exc:
            raise CheckpointError(f"Failed to create ONNX session for '{path}': {exc}") from exc
        self.input_name = self.session.get_inputs()[0].name
        self.device = "cpu" if not providers else providers[0]
        logger.info("ONNX session created with providers=%s", self.session.get_providers())

    def predict_logits(self, tensor: torch.Tensor) -> np.ndarray:
        inputs = tensor.detach().cpu().numpy()
        outputs = self.session.run(None, {self.input_name: inputs})
        return np.asarray(outputs[0])


def _auto_onnx_providers() -> list[str]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    order = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return [p for p in order if p in available] or available


_BACKENDS: dict[str, type[_Backend]] = {
    "pytorch": _PyTorchBackend,
    "torchscript": _TorchScriptBackend,
    "onnx": _OnnxBackend,
}


class ModelLoader:
    """Singleton model provider with lazy, thread-safe initialization.

    Usage::

        loader = ModelLoader.get_instance(config)
        probs = loader.predict_logits(tensor)

    The same loader (and therefore the same weights, session or jit module)
    is returned on every call.  ``configure`` closes the previous backend and
    lazily initializes the new one.
    """

    _instance: "ModelLoader | None" = None
    _instance_lock = threading.Lock()

    def __init__(
        self,
        config: InferenceConfig | None = None,
        model: nn.Module | None = None,
        cache: InferenceCache | None = None,
    ) -> None:
        self.config = config or InferenceConfig()
        self._model_override = model
        self.cache = cache or InferenceCache()
        self._backend: _Backend | None = None
        self._load_lock = threading.RLock()
        self._closed = False
        # Caps concurrent forward passes so torch's intra-op threads never
        # oversubscribe the CPU (8 concurrent inferences × 8 torch threads
        # on an 8-core box thrashes ~16× slower single-request latency).
        self._infer_semaphore = threading.BoundedSemaphore(
            settings.INFERENCE_MAX_CONCURRENCY or _cpu_concurrency()
        )

    # ------------------------------------------------------------------
    # Singleton access
    # ------------------------------------------------------------------

    @classmethod
    def get_instance(
        cls,
        config: InferenceConfig | None = None,
        model: nn.Module | None = None,
    ) -> "ModelLoader":
        """Return the process-wide singleton (lazy; config on first call)."""
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls(config=config, model=model)
            return cls._instance

    def configure(self, config: InferenceConfig) -> None:
        """Reconfigure (closes the current backend, reloads lazily)."""
        with self._load_lock:
            if self._backend is not None:
                self._backend.close()
            self._backend = None
            self.config = config
            logger.info("ModelLoader reconfigured: %s", self.config)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> _Backend:
        if self._backend is not None:
            return self._backend
        with self._load_lock:
            if self._backend is not None:
                return self._backend
            if self._closed:
                raise ModelNotLoaded("ModelLoader has been closed")
            if self.config.backend not in _BACKENDS:
                raise BackendNotAvailable(
                    f"Unknown backend '{self.config.backend}'. "
                    f"Supported: {', '.join(SUPPORTED_BACKENDS)}"
                )
            backend_cls = _BACKENDS[self.config.backend]
            logger.info(
                "Loading model: backend=%s device=%s checkpoint=%s",
                self.config.backend, self.config.resolve_device(), self.config.checkpoint_path,
            )
            self._backend = backend_cls(self.config, self._model_override)
            logger.info(
                "Model loaded: backend=%s device=%s architecture=%s",
                self._backend.name, self._backend.device, self.model_name,
            )
            return self._backend

    def load(self) -> "_Backend":
        """Force loading (no-op if already loaded)."""
        return self._ensure_loaded()

    def warmup(self, n_passes: int = 1) -> bool:
        """Run a best-effort forward pass to warm caches and first-time
        allocations (cuDNN autotune, page faults, lazy kernels).

        Returns ``True`` when a pass ran, ``False`` when the backend is a
        legacy HOG/SVM classifier (no torch tensor path) or the model is
        not loadable.  Never raises — startup must not fail on warmup.
        """
        if not self.config.backend in _BACKENDS or self.config.backend == "legacy":
            return False
        try:
            backend = self._ensure_loaded()
            batch = 1
            n_channels = 3
            size = self.config.input_size or 128
            tensor = torch.zeros(
                (batch, n_channels, size, size),
                dtype=torch.float32,
                device=backend.device,
            )
            with self._infer_semaphore:
                backend.predict_logits(tensor)
            logger.info("Model warmup complete (backend=%s)", backend.name)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Model warmup skipped: %s", exc)
            return False

    @property
    def loaded(self) -> bool:
        return self._backend is not None

    @property
    def backend_name(self) -> str:
        return self.config.backend

    @property
    def device_str(self) -> str:
        if self._backend is None:
            return str(self.config.resolve_device())
        return self._backend.device

    @property
    def model(self) -> nn.Module:
        """Raw module for the pytorch backend (raises otherwise)."""
        backend = self._ensure_loaded()
        if not isinstance(backend, _PyTorchBackend):
            raise BackendNotAvailable("Raw nn.Module access requires backend='pytorch'")
        return backend.model

    @property
    def model_name(self) -> str:
        return self.config.model_name

    @property
    def version(self) -> str:
        """Model version from training metadata (cached)."""
        def _load() -> str:
            meta_path = Path(self.config.metadata_dir) / "training_metadata.json"
            if meta_path.is_file():
                try:
                    with open(meta_path) as f:
                        meta = json.load(f)
                    version = meta.get("version")
                    if version:
                        return str(version)
                except (OSError, json.JSONDecodeError):
                    pass
            return "1.0.0"

        return self.cache.get_or_set("model_version", _load)

    @property
    def class_names(self) -> list[str]:
        """Breed labels (config override or feature metadata; cached)."""

        def _load() -> list[str]:
            if self.config.class_names:
                return list(self.config.class_names)
            from ml.pytorch.config import config as ml_config

            meta_path = ml_config.processed_dir / "feature_metadata.json"
            if meta_path.is_file():
                try:
                    with open(meta_path) as f:
                        meta = json.load(f)
                    breeds = meta.get("breeds")
                    if breeds:
                        return list(breeds)
                except (OSError, json.JSONDecodeError):
                    pass
            return [str(i) for i in range(self.config.num_classes)]

        return self.cache.get_or_set("class_names", _load)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_logits(self, tensor: torch.Tensor) -> np.ndarray:
        """Raw logits for a (B, C, H, W) tensor (backend-agnostic)."""
        backend = self._ensure_loaded()
        try:
            with self._infer_semaphore:
                return backend.predict_logits(tensor)
        except Exception as exc:
            raise PredictionError(f"Backend '{backend.name}' failed: {exc}") from exc

    def close(self) -> None:
        with self._load_lock:
            if self._backend is not None:
                self._backend.close()
            self._backend = None
            self._closed = True

    def __enter__(self) -> "ModelLoader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
