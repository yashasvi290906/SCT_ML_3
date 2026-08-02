"""Grad-CAM++ (Chattopadhay et al., 2018).

Improves Grad-CAM when an image contains multiple instances of the target
class by weighting each pixel with a second-order term derived from the
activations and gradients, then summing over spatial positions.
"""

from __future__ import annotations

import numpy as np
import torch

from app.services.explainability.base import CAMStrategy
from app.services.explainability.factory import CAMFactory


@CAMFactory.register("gradcam++")
@CAMFactory.register("gradcampp")
class GradCAMPlusPlusStrategy(CAMStrategy):
    """Grad-CAM++ (higher-order gradient weighting)."""

    name = "gradcam++"

    def _compute_cam(
        self,
        activations: torch.Tensor,
        gradients: torch.Tensor,
    ) -> np.ndarray:
        grads2 = gradients ** 2
        grads3 = grads2 * gradients
        denom = (
            2.0 * grads2
            + torch.sum(activations * grads3, dim=(2, 3), keepdim=True)
            + self.config.eps
        )
        alpha = grads2 / denom
        weights = torch.relu(gradients) * alpha
        weights = weights.sum(dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * activations, dim=1)
        cam = torch.relu(cam)
        return cam.detach().cpu().numpy()
