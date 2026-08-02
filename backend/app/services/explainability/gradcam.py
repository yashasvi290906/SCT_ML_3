"""Grad-CAM (Selvaraju et al., 2017).

Class-discriminative localization map: the channels of the last feature
block are weighted by their globally average-pooled gradients with respect
to the target class score.
"""

from __future__ import annotations

import numpy as np
import torch

from app.services.explainability.base import CAMStrategy
from app.services.explainability.factory import CAMFactory


@CAMFactory.register("gradcam")
class GradCAMStrategy(CAMStrategy):
    """Vanilla Grad-CAM."""

    name = "gradcam"

    def _compute_cam(
        self,
        activations: torch.Tensor,
        gradients: torch.Tensor,
    ) -> np.ndarray:
        weights = gradients.mean(dim=(2, 3), keepdim=True)     # (B, C, 1, 1)
        cam = torch.sum(weights * activations, dim=1)          # (B, H, W)
        cam = torch.relu(cam)
        return cam.detach().cpu().numpy()
