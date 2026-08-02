"""Image preprocessing pipeline for PetInsight AI.

All functions operate on numpy arrays in HWC format (BGR channel order, OpenCV
convention). The pipeline is composable via `build_pipeline()`.

Usage:
    pipeline = build_pipeline(target_size=(128, 128))
    result = pipeline(raw_image)
"""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from app.config.dataset import dataset_config

Operation = Callable[[np.ndarray], np.ndarray]


def _to_3ch(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def resize_with_pad(
    image: np.ndarray,
    target_size: tuple[int, int],
    pad_color: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Resize to *target_size* while preserving aspect ratio.

    Adds black (or *pad_color*) borders so the output is exactly *target_size*
    without distortion.
    """
    image = _to_3ch(image)
    h, w, _ = image.shape
    target_w, target_h = target_size
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    top = (target_h - new_h) // 2
    bottom = target_h - new_h - top
    left = (target_w - new_w) // 2
    right = target_w - new_w - left

    return cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color,
    )


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert to grayscale.

    Output remains 3-channel (BGR) so downstream ops don't need to handle
    a different number of channels.
    """
    image = _to_3ch(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def normalize(
    image: np.ndarray,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Scale pixel values to [0, 1] then apply per-channel *mean* / *std*.

    Default values are ImageNet statistics (common transfer-learning baseline).
    """
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    return (image.astype(np.float32, copy=False) / 255.0 - mean_arr) / std_arr


def reduce_noise(image: np.ndarray, strength: int = 10) -> np.ndarray:
    """Non-Local Means Denoising.

    *strength* controls the filter intensity:
        5  = mild
        10 = moderate (default)
        15 = strong
    """
    image = _to_3ch(image)
    return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)


def equalize_histogram(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization (CLAHE).

    Operates on the L-channel in LAB space so colour balance is preserved.
    *clip_limit* controls contrast amplification (default 2.0).
    """
    image = _to_3ch(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


class PreprocessingPipeline:
    """Composable image preprocessing pipeline (ops built once, reused)."""

    def __init__(
        self,
        target_size: tuple[int, int] = dataset_config.IMAGE_SIZE,
        use_grayscale: bool = False,
        use_hist_equal: bool = False,
        denoise_strength: int | None = None,
        normalize_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        normalize_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        self.target_size = target_size
        self.use_grayscale = use_grayscale
        self.use_hist_equal = use_hist_equal
        self.denoise_strength = denoise_strength
        self.normalize_mean = normalize_mean
        self.normalize_std = normalize_std
        self._steps: list[tuple[str, Operation]] | None = None

    def build(self) -> list[tuple[str, Operation]]:
        """Return the ordered operation list (built once, then reused)."""
        if self._steps is not None:
            return self._steps

        steps: list[tuple[str, Operation]] = []

        steps.append(("resize", lambda img: resize_with_pad(img, self.target_size)))

        if self.use_grayscale:
            steps.append(("grayscale", to_grayscale))

        if self.use_hist_equal:
            steps.append(("histogram_eq", equalize_histogram))

        if self.denoise_strength is not None:
            steps.append((
                "denoise",
                lambda img: reduce_noise(img, self.denoise_strength),
            ))

        if self.normalize_mean is not None:
            steps.append((
                "normalize",
                lambda img: normalize(img, self.normalize_mean, self.normalize_std),
            ))

        self._steps = steps
        return steps

    def __call__(self, image: np.ndarray) -> np.ndarray:
        for _name, fn in self.build():
            image = fn(image)
        return image


def build_pipeline(
    target_size: tuple[int, int] = dataset_config.IMAGE_SIZE,
    use_grayscale: bool = False,
    use_hist_equal: bool = False,
    denoise_strength: int | None = None,
    normalize_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    normalize_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> PreprocessingPipeline:
    """Create a ready-to-use preprocessing pipeline.

    Shortcut for ``PreprocessingPipeline(...)`` — see its docstring for details.
    """
    return PreprocessingPipeline(
        target_size=target_size,
        use_grayscale=use_grayscale,
        use_hist_equal=use_hist_equal,
        denoise_strength=denoise_strength,
        normalize_mean=normalize_mean,
        normalize_std=normalize_std,
    )
