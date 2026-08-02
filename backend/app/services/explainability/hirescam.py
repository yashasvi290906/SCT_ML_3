"""HiResCAM (Draelos & Carin, 2021).

Computes the CAM as an element-wise product of activations and gradients
before summing channels, preserving full spatial resolution instead of
collapsing the gradient map with global average pooling.
"""

from __future__ import annotations

import numpy as np
import torch

from app.services.explainability.base import CAMStrategy
from app.services.explainability.factory import CAMFactory


@CAMFactory.register("hirescam")
class HiResCAMStrategy(CAMStrategy):
    """HiResCAM — element-wise activation×gradient maps."""

    name = "hirescam"

    def _compute_cam(
        self,
        activations: torch.Tensor,
        gradients: torch.Tensor,
    ) -> np.ndarray:
        cam = torch.sum(activations * gradients, dim=1)        # (B, H, W)
        cam = torch.relu(cam)
        return cam.detach().cpu().numpy()
