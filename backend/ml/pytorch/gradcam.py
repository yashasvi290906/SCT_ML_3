"""Class Activation Mapping (CAM) family - Grad-CAM and extensible base.

Grad-CAM (Selvaraju et al., 2017) produces a class-discriminative
localization map: the channels of the final convolutional block are
weighted by their globally average-pooled gradients with respect to the
target class score, ReLU'd and normalized.

Architecture
------------
* ``CAMExplainer`` -- shared machinery: automatic target-layer discovery,
  hook registration with guaranteed cleanup, one gradient-enabled
  forward/backward pass, timing, OOM handling.
* ``CAMStrategy`` subclasses -- the pure CAM math. Adding Grad-CAM++,
  LayerCAM, Saliency or Integrated Gradients means subclassing
  ``CAMStrategy`` (or ``CAMExplainer`` for methods that do not use
  hooks) and registering it with ``register_method``; the engine and
  visualization layers are untouched.

Model compatibility
-------------------
The last ``nn.Conv2d`` in the module tree is detected automatically
(EfficientNet-B0 -> ``features.8.0``, ResNet -> ``layer4[2].conv3``,
MobileNet -> ``features[-1][0]``, ConvNeXt -> the final stage block).
No layer indices are hardcoded. Vision Transformers have no conv layers
and instead register an attention-based extractor: pass
``target_layer="blocks.-1"``-style module or subclass ``CAMExplainer``
and override ``generate``. ONNX / TensorRT / quantized models run the
same pipeline by wrapping their runner in an ``nn.Module`` facade with a
conv-like output; only the facade changes.

Inplace activations
-------------------
Models that use ``nn.ReLU(inplace=True)`` directly after the hooked
layer are supported: the forward hook returns a clone of the layer
output, so downstream inplace ops can never corrupt the captured
pre-activation tensor or trip autograd's inplace-on-view guards.
Gradients are recovered with ``torch.autograd.grad`` against the
captured (graph-connected) activations instead of a backward hook -
bit-identical results, compatible with inplace ops.

Thread safety & memory
----------------------
``generate`` is serialized per explainer instance via a lock, so
concurrent FastAPI requests can never interleave forward/backward
passes and corrupt activation buffers. Hooks are registered per call
and removed in a ``finally`` block - stale hooks are impossible, even
when the backward pass raises or CUDA runs out of memory.
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import numpy as np
import torch
import torch.nn as nn

from ml.pytorch.utils import (
    ExplainabilityError,
    GradientComputationError,
    HookRegistrationError,
    Timer,
    UnsupportedArchitectureError,
)

logger = logging.getLogger("ml.pytorch.explainability.gradcam")


# ---------------------------------------------------------------------------
# Hook management
# ---------------------------------------------------------------------------

class HookManager:
    """Registers a forward hook on a module and owns its cleanup.

    The forward hook returns a clone of the module output, so inplace
    activations downstream (e.g. ``ReLU(inplace=True)``) never corrupt
    the captured pre-activation tensor or trip autograd's inplace-on-
    view guards. Gradients are recovered by the caller via
    ``torch.autograd.grad`` against the captured (graph-connected)
    activations, which is bit-identical to a full backward hook while
    being compatible with inplace ops.

    The captured buffers are cleared on ``remove()`` so no stale tensors
    (and no stale gradient references) survive a call.
    """

    def __init__(self, module: nn.Module, module_name: str) -> None:
        self._module = module
        self._module_name = module_name
        self._handles: list[Any] = []
        self.activations: list[torch.Tensor] = []
        self._capture_flag = threading.local()

    def register(self) -> None:
        try:
            forward_handle = self._module.register_forward_hook(self._forward_hook)
        except Exception as exc:
            self.remove()
            raise HookRegistrationError(
                f"Could not register hooks on '{self._module_name}': {exc}"
            ) from exc
        self._handles = [forward_handle]
        logger.info("Forward hooks registered on '%s'", self._module_name)

    @contextmanager
    def capture(self) -> Iterator[None]:
        """Scope during which the hook records activations.

        The flag is thread-local, so concurrent forwards through the
        same module from other threads (e.g. ``ModelManager.predict``
        under ``no_grad`` while another request is being explained) never
        pollute the captured buffers.
        """
        self._capture_flag.active = True
        try:
            yield
        finally:
            self._capture_flag.active = False

    def _forward_hook(
        self, module: nn.Module, inputs: Any, output: Any
    ) -> torch.Tensor:
        if getattr(self._capture_flag, "active", False):
            self.activations.append(output)
        return output.clone()

    @property
    def is_registered(self) -> bool:
        return len(self._handles) == 1

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.activations.clear()


@dataclass(frozen=True)
class CAMOutput:
    """Raw result of a CAM forward/backward pass."""

    raw_cam: np.ndarray
    forward_ms: float
    backward_ms: float
    target_layer: str
    activations_shape: tuple[int, ...]


# ---------------------------------------------------------------------------
# CAM math strategies
# ---------------------------------------------------------------------------

class CAMStrategy(ABC):
    """Pure CAM math: activations + gradients -> raw class activation map.

    Subclasses must not touch the model, hooks or memory - only tensor
    arithmetic. This keeps new methods (Grad-CAM++, LayerCAM, Score-CAM,
    ...) to a few lines.
    """

    name: str = "cam"

    @abstractmethod
    def compute(self, activations: torch.Tensor, gradients: torch.Tensor) -> np.ndarray:
        """Return the raw CAM as float32 numpy in model feature space."""


# ---------------------------------------------------------------------------
# Method registry (Grad-CAM++, LayerCAM, Saliency, IG plug in here)
# ---------------------------------------------------------------------------

_METHOD_REGISTRY: dict[str, type[CAMStrategy]] = {}


def register_method(name: str) -> Callable[[type[CAMStrategy]], type[CAMStrategy]]:
    """Decorator registering a CAM strategy class under ``name``."""

    def decorator(cls: type[CAMStrategy]) -> type[CAMStrategy]:
        _METHOD_REGISTRY[name] = cls
        logger.info("Registered explainability method '%s'", name)
        return cls

    return decorator


def list_methods() -> list[str]:
    return sorted(_METHOD_REGISTRY)


@register_method("gradcam")
class GradCAM(CAMStrategy):
    """Vanilla Grad-CAM: channel weights = GAP of gradients."""

    name = "gradcam"

    def compute(self, activations: torch.Tensor, gradients: torch.Tensor) -> np.ndarray:
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu(torch.sum(weights * activations, dim=1))
        cam = cam.detach().cpu().numpy()
        if cam.ndim == 3:
            cam = cam[0]
        return cam


# ---------------------------------------------------------------------------
# Target-layer discovery
# ---------------------------------------------------------------------------

def find_last_conv_layer(model: nn.Module) -> tuple[str, nn.Module]:
    """Locate the final ``nn.Conv2d`` in the module tree.

    Raises ``UnsupportedArchitectureError`` when the model has no conv
    layers (e.g. a pure MLP or a ViT without a registered extractor).
    """
    candidates: list[tuple[str, nn.Module]] = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d)
    ]
    if not candidates:
        raise UnsupportedArchitectureError(
            "No nn.Conv2d layer found in the model. Pass an explicit "
            "target_layer or provide a conv-feature extractor for "
            "attention-based architectures (e.g. ViT)."
        )
    return candidates[-1]


# ---------------------------------------------------------------------------
# Explainer machinery
# ---------------------------------------------------------------------------

class CAMExplainer:
    """Hook-based CAM generator shared by all CAM-style methods.

    A per-instance lock serializes ``generate`` calls, so concurrent
    requests on one model are safe. Hooks live only for the duration of
    a single ``generate`` call.
    """

    strategy: CAMStrategy

    def __init__(
        self,
        model: nn.Module,
        target_layer: str | nn.Module | None = None,
    ) -> None:
        self._model = model
        self._device = next(model.parameters()).device
        self._lock = threading.Lock()
        self._target_layer: nn.Module
        self._target_layer_name: str
        self._target_layer, self._target_layer_name = self._resolve_target_layer(
            model, target_layer
        )
        logger.info("Grad-CAM initialized (target layer '%s', device %s)", self._target_layer_name, self._device)

    @staticmethod
    def _resolve_target_layer(
        model: nn.Module,
        target_layer: str | nn.Module | None,
    ) -> tuple[nn.Module, str]:
        if isinstance(target_layer, nn.Module):
            return target_layer, getattr(target_layer, "__name__", "custom-target")
        if isinstance(target_layer, str):
            module: Any = model
            for part in target_layer.split("."):
                if not hasattr(module, part):
                    raise UnsupportedArchitectureError(
                        f"Target layer '{target_layer}' not found on the model"
                    )
                module = getattr(module, part)
            return module, target_layer
        name, module = find_last_conv_layer(model)
        return module, name

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> CAMOutput:
        """Run one gradient-enabled forward/backward and return the raw CAM."""
        with self._lock:
            hooks = HookManager(self._target_layer, self._target_layer_name)
            hooks.register()
            forward_timer = Timer().start()
            backward_timer = Timer().start()
            try:
                with torch.enable_grad():
                    tensor = input_tensor.detach().clone().requires_grad_(True)
                    if tensor.ndim == 3:
                        tensor = tensor.unsqueeze(0)
                    with hooks.capture():
                        logits = self._model(tensor)
                    forward_ms = forward_timer.elapsed_ms()
                    score = logits[0, class_idx]
                    activations = hooks.activations[-1]
                    gradients = torch.autograd.grad(score, activations)[0]
                    backward_ms = backward_timer.elapsed_ms()
                raw_cam = self.strategy.compute(activations, gradients)
                return CAMOutput(
                    raw_cam=np.asarray(raw_cam, dtype=np.float32),
                    forward_ms=round(forward_ms, 2),
                    backward_ms=round(backward_ms, 2),
                    target_layer=self._target_layer_name,
                    activations_shape=tuple(activations.shape),
                )
            except torch.cuda.OutOfMemoryError as exc:
                raise ExplainabilityError(
                    "CUDA out of memory during Grad-CAM forward/backward"
                ) from exc
            except (IndexError, RuntimeError) as exc:
                raise GradientComputationError(
                    f"Gradient computation failed (class_idx={class_idx}): {exc}"
                ) from exc
            except Exception as exc:
                raise ExplainabilityError(f"CAM computation failed: {exc}") from exc
            finally:
                hooks.remove()
                if self._device.type == "cuda":
                    torch.cuda.empty_cache()

    def close(self) -> None:
        """No persistent state exists, but keeps the interface symmetric."""
        return None


def create_explainer(
    method: str,
    model: nn.Module,
    target_layer: str | nn.Module | None = None,
) -> CAMExplainer:
    """Build a CAM explainer for the named method."""
    strategy_cls = _METHOD_REGISTRY.get(method)
    if strategy_cls is None:
        raise UnsupportedArchitectureError(
            f"Unknown explainability method '{method}'. "
            f"Available: {list_methods()}"
        )
    explainer = CAMExplainer(model, target_layer=target_layer)
    explainer.strategy = strategy_cls()
    return explainer


__all__ = [
    "CAMOutput",
    "CAMStrategy",
    "CAMExplainer",
    "GradCAM",
    "HookManager",
    "create_explainer",
    "find_last_conv_layer",
    "list_methods",
    "register_method",
]
