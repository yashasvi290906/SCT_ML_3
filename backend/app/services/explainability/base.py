"""Base classes for CAM-based explainability strategies.

The :class:`CAMStrategy` abstract base class owns the full hook lifecycle
(automatic registration and guaranteed cleanup) plus the shared
forward/backward orchestration.  Gradients are captured by retaining the
target layer's activations (``retain_grad``) during a forward pass with
gradients enabled, which is compatible with inplace layers and avoids the
custom-function wrapper of ``register_full_backward_hook``.  Concrete
strategies only implement ``_compute_cam``, which turns captured activations
and gradients into a raw activation map.
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from app.services.explainability.utils import (
    ExplainabilityError,
    max_normalize,
)

logger = logging.getLogger(__name__)


@dataclass
class CamConfig:
    """Configuration shared by every CAM strategy."""

    target_layer: str | None = None  # None = auto-select last feature block
    relu_after: bool = True
    normalize: bool = True
    eps: float = 1e-8


@dataclass
class CamResult:
    """Per target-class CAM outputs for a whole batch."""

    target_class: int
    cam: np.ndarray          # (B, H, W) float32 raw activation map (post-ReLU)
    heatmaps: np.ndarray     # (B, H, W) float32, resized to model input, [0, 1]
    activations: np.ndarray  # (B, C, H, W) float32 captured activations
    gradients: np.ndarray    # (B, C, H, W) float32 captured gradients


@dataclass
class ExplainOutput:
    """Full output of a strategy.explain() call."""

    results: list[CamResult]
    logits: torch.Tensor
    probs: torch.Tensor


def resolve_target_layer(
    model: nn.Module,
    target_layer: str | nn.Module | None = None,
) -> tuple[str, nn.Module]:
    """Resolve the CAM target layer from a name, module or None (auto).

    Auto-selection picks the last feature block of ``model.features``,
    falling back to the last ``nn.Conv2d`` in the whole model.  The resolved
    module must emit 4D tensors; this is validated at forward time.
    """
    if isinstance(target_layer, nn.Module):
        for name, module in model.named_modules():
            if module is target_layer:
                return name, module
        return target_layer.__class__.__name__, target_layer

    if target_layer is None:
        features = getattr(model, "features", None)
        if isinstance(features, nn.Sequential) and len(features) > 0:
            return f"features.{len(features) - 1}", features[-1]
        for name, module in reversed(list(model.named_modules())):
            if isinstance(module, nn.Conv2d):
                return name, module
        raise ExplainabilityError(
            "Could not auto-select a CAM target layer (no model.features / Conv2d found)"
        )

    module: Any = model
    current_name: list[str] = []
    for part in target_layer.split("."):
        current_name.append(part)
        if part.lstrip("-").isdigit():
            module = module[int(part)]
        else:
            module = getattr(module, part)
    if not isinstance(module, nn.Module):
        raise ExplainabilityError(
            f"Target layer '{target_layer}' resolved to {type(module).__name__}, not an nn.Module"
        )
    return ".".join(current_name), module


class CAMStrategy(ABC):
    """Strategy pattern base for gradient-weighted class activation maps.

    All strategies share:

    * automatic hook registration at the start of ``explain``,
    * guaranteed hook removal and tensor release at the end (also via
      context manager or :meth:`close`),
    * a single forward pass per batch and one backward pass per target class,
    * gradients read from the retained activation tensor (inplace-safe).
    """

    name: str = "cam"

    def __init__(
        self,
        model: nn.Module,
        target_layer: str | nn.Module | None = None,
        device: torch.device | None = None,
        config_override: CamConfig | None = None,
    ) -> None:
        self.model = model
        from ml.pytorch.config import config as ml_config

        self.device = device or torch.device(ml_config.device)
        self.config = config_override or CamConfig()
        self.target_name, self.target_module = resolve_target_layer(
            model, self.config.target_layer or target_layer
        )
        self._forward_handle: Any = None
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        # Serialises explain() calls: hook buffers are shared instance state
        # and must never be written by two threads at once.
        self._lock = threading.Lock()
        logger.info("XAI strategy '%s' — target layer: %s", self.name, self.target_name)

    # ------------------------------------------------------------------
    # Hook lifecycle
    # ------------------------------------------------------------------

    def _register_hooks(self) -> None:
        if self._forward_handle is not None:
            return
        self._forward_handle = self.target_module.register_forward_hook(
            self._on_forward
        )
        logger.debug("Hooks registered on %s", self.target_name)

    def _remove_hooks(self) -> None:
        if self._forward_handle is not None:
            self._forward_handle.remove()
        self._forward_handle = None
        self._activations = None
        self._gradients = None
        logger.debug("Hooks removed from %s", self.target_name)

    def _on_forward(self, module: nn.Module, inputs: Any, output: torch.Tensor) -> None:
        output.retain_grad()
        self._activations = output

    def close(self) -> None:
        """Remove all hooks and release captured tensors (idempotent)."""
        self._remove_hooks()

    def __enter__(self) -> "CAMStrategy":
        self._register_hooks()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Strategy-specific computation
    # ------------------------------------------------------------------

    @abstractmethod
    def _compute_cam(self, activations: torch.Tensor, gradients: torch.Tensor) -> np.ndarray:
        """Return the raw activation map ``(B, H, W)`` for a batch."""

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def explain(
        self,
        images: torch.Tensor,
        target_classes: list[int] | None = None,
    ) -> ExplainOutput:
        """Compute CAMs for one batch with a single forward pass.

        One backward pass is executed per requested target class; gradients
        and activations are released as soon as the class CAM is computed.
        Hooks are guaranteed to be removed before returning.
        """
        with self._lock:
            return self._explain_locked(images, target_classes)

    def _explain_locked(self, images, target_classes) -> ExplainOutput:
        self._register_hooks()
        try:
            images = images.to(self.device)
            images.requires_grad_(True)

            outputs = self.model(images)
            probs = torch.softmax(outputs, dim=1)

            activations = self._activations
            if activations is None or activations.ndim != 4:
                raise ExplainabilityError(
                    f"Target layer '{self.target_name}' did not produce 4D "
                    f"activations (got {None if activations is None else activations.ndim}D). "
                    "Pick a convolutional feature layer."
                )

            if target_classes is None:
                target_classes = torch.argmax(probs, dim=1).tolist()
            target_classes = [int(c) for c in target_classes]
            if any(c < 0 or c >= outputs.shape[1] for c in target_classes):
                raise ExplainabilityError(
                    f"Target classes {target_classes} out of range "
                    f"[0, {outputs.shape[1]})"
                )

            results: list[CamResult] = []
            for i, class_idx in enumerate(target_classes):
                self.model.zero_grad(set_to_none=True)
                activations.grad = None
                score = outputs[:, class_idx].sum()
                score.backward(retain_graph=(i < len(target_classes) - 1))

                gradients = activations.grad
                if gradients is None:
                    raise ExplainabilityError("No gradient captured for target layer")
                gradients = gradients.detach()

                cam = self._compute_cam(activations.detach(), gradients)
                heatmaps = self._resize_heatmaps(cam, (images.shape[2], images.shape[3]))
                results.append(
                    CamResult(
                        target_class=class_idx,
                        cam=cam,
                        heatmaps=heatmaps,
                        activations=activations.detach().cpu().numpy(),
                        gradients=gradients.cpu().numpy(),
                    )
                )
                del gradients, cam
            return ExplainOutput(results=results, logits=outputs, probs=probs)
        finally:
            self._remove_hooks()

    def _resize_heatmaps(
        self,
        cam: np.ndarray,
        output_size: tuple[int, int],
    ) -> np.ndarray:
        """Resize raw CAMs to the model input resolution (OpenCV) and normalize."""
        import cv2

        out_h, out_w = output_size
        resized = np.stack(
            [
                cv2.resize(cam[i], (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                for i in range(cam.shape[0])
            ]
        ).astype(np.float32)
        if self.config.normalize:
            resized = max_normalize(resized)
        return resized
