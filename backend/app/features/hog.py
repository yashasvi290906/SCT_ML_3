"""HOG (Histogram of Oriented Gradients) feature extraction.

Two backends are available:
  - **scikit-image** (default) — flexible, well-documented, supports arbitrary
    image sizes and built-in visualisation.
  - **OpenCV** — optimised for speed; images are automatically resized to a
    compatible window size if needed.

Usage:
    from app.features import extract_hog, visualize_hog

    vec = extract_hog(image)                 # default params, skimage backend
    vec = extract_hog(image, backend="opencv")
    hog_image = visualize_hog(image)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import cv2
import numpy as np
from skimage import exposure
from skimage.feature import hog as sk_hog


class HogBackend(str, Enum):
    SKIMAGE = "skimage"
    OPENCV = "opencv"


@dataclass(frozen=True)
class HogConfig:
    """Configuration for HOG feature extraction.

    Attributes
    ----------
    orientations : int
        Number of orientation bins (default 9).  9 bins (0–160°, 20° increments)
        is the standard from Dalal & Triggs (2005).
    pixels_per_cell : tuple[int, int]
        Size of each cell in pixels (default (8, 8)).
    cells_per_block : tuple[int, int]
        Number of cells per normalisation block (default (2, 2)).
    block_norm : str
        Block normalisation method.  Options (scikit-image):
        ``"L1"``, ``"L1-sqrt"``, ``"L2"``, ``"L2-Hys"`` (default).
        ``"L2-Hys"`` is the original Dalal-Triggs method (L2 followed by
        clipping + renormalisation).
    transform_sqrt : bool
        Apply power-law (gamma) compression before computing gradients.
        Reduces the influence of extreme lighting (default False).
    backend : HogBackend
        Which library to use for computation.  ``"skimage"`` (default) is more
        flexible.  ``"opencv"`` is faster but may resize the image.
    """

    orientations: int = 9
    pixels_per_cell: tuple[int, int] = (8, 8)
    cells_per_block: tuple[int, int] = (2, 2)
    block_norm: Literal["L1", "L1-sqrt", "L2", "L2-Hys"] = "L2-Hys"
    transform_sqrt: bool = False
    backend: HogBackend = HogBackend.SKIMAGE


_DEFAULT_CFG = HogConfig()


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _to_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    if image.dtype == np.float32 or image.dtype == np.float64:
        if image.max() <= 1.0:
            return (image * 255).astype(np.uint8)
        return np.clip(image, 0, 255).astype(np.uint8)
    return image.astype(np.uint8)


def _compute_skimage(image: np.ndarray, cfg: HogConfig) -> np.ndarray:
    gray = _to_gray(image)
    return sk_hog(
        gray,
        orientations=cfg.orientations,
        pixels_per_cell=cfg.pixels_per_cell,
        cells_per_block=cfg.cells_per_block,
        block_norm=cfg.block_norm,
        transform_sqrt=cfg.transform_sqrt,
        feature_vector=True,
    )


def _compute_opencv(image: np.ndarray, cfg: HogConfig) -> np.ndarray:
    gray = _to_gray(_to_uint8(image))
    cell_w, cell_h = cfg.pixels_per_cell
    block_w, block_h = cfg.cells_per_block
    win_w = (gray.shape[1] // cell_w) * cell_w
    win_h = (gray.shape[0] // cell_h) * cell_h
    if win_w != gray.shape[1] or win_h != gray.shape[0]:
        gray = cv2.resize(gray, (win_w, win_h), interpolation=cv2.INTER_LINEAR)
    hog = cv2.HOGDescriptor(
        _winSize=(win_w, win_h),
        _blockSize=(block_w * cell_w, block_h * cell_h),
        _blockStride=(cell_w, cell_h),
        _cellSize=(cell_w, cell_h),
        _nbins=cfg.orientations,
    )
    vec = hog.compute(gray)
    return vec.flatten()


@dataclass
class HogDescriptor:
    """Result of HOG feature extraction.

    Attributes
    ----------
    vector : np.ndarray
        1-D feature vector.
    config : HogConfig
        The configuration used for extraction.
    expected_input_size : tuple[int, int] | None
        Image size expected by the descriptor (``None`` for scikit-image,
        which accepts arbitrary sizes).
    """

    vector: np.ndarray
    config: HogConfig
    expected_input_size: tuple[int, int] | None = None


@dataclass
class HOGVisualization:
    """Result of HOG visualisation.

    Attributes
    ----------
    image : np.ndarray
        HOG visualisation image (uint8, 0–255).  Brightness corresponds to
        gradient strength.
    original_shape : tuple[int, int]
        (Height, Width) of the input image before processing.
    """

    image: np.ndarray
    original_shape: tuple[int, int]


def extract_hog(
    image: np.ndarray,
    config: HogConfig | None = None,
    *,
    backend: HogBackend | str | None = None,
    orientations: int | None = None,
    pixels_per_cell: tuple[int, int] | None = None,
    cells_per_block: tuple[int, int] | None = None,
    block_norm: str | None = None,
    transform_sqrt: bool | None = None,
) -> HogDescriptor:
    """Extract HOG feature vector from *image*.

    Parameters
    ----------
    image : np.ndarray
        Input image (HWC, any channel count; BGR or RGB; uint8 or float).
    config : HogConfig, optional
        Full configuration object.  Overridden by any explicit keyword args.
    backend : HogBackend | str, optional
        Shortcut to set the backend without building a full ``HogConfig``.
    orientations, pixels_per_cell, cells_per_block, block_norm, transform_sqrt :
        Individual parameter overrides.  Falls back to ``HogConfig()`` defaults.

    Returns
    -------
    HogDescriptor
        A dataclass with ``.vector`` (1-D numpy array) and ``.config``.

    Example
    -------
    >>> desc = extract_hog(image)
    >>> desc.vector.shape
    (47412,)

    >>> desc = extract_hog(image, backend="opencv", orientations=6)
    >>> desc.vector.shape
    (4536,)
    """
    cfg = HogConfig()
    if config is not None:
        cfg = config
    if backend is not None:
        if isinstance(backend, str):
            backend = HogBackend(backend)
        object.__setattr__(cfg, "backend", backend)
    if orientations is not None:
        object.__setattr__(cfg, "orientations", orientations)
    if pixels_per_cell is not None:
        object.__setattr__(cfg, "pixels_per_cell", pixels_per_cell)
    if cells_per_block is not None:
        object.__setattr__(cfg, "cells_per_block", cells_per_block)
    if block_norm is not None:
        object.__setattr__(cfg, "block_norm", block_norm)
    if transform_sqrt is not None:
        object.__setattr__(cfg, "transform_sqrt", transform_sqrt)

    if cfg.backend == HogBackend.SKIMAGE:
        vec = _compute_skimage(image, cfg)
        desc = HogDescriptor(vector=vec, config=cfg)
    elif cfg.backend == HogBackend.OPENCV:
        gray = _to_gray(_to_uint8(image))
        cell_w, cell_h = cfg.pixels_per_cell
        win_w = (gray.shape[1] // cell_w) * cell_w
        win_h = (gray.shape[0] // cell_h) * cell_h
        vec = _compute_opencv(image, cfg)
        desc = HogDescriptor(
            vector=vec,
            config=cfg,
            expected_input_size=(win_h, win_w),
        )
    else:
        raise ValueError(f"Unknown backend: {cfg.backend}")

    return desc


def visualize_hog(
    image: np.ndarray,
    config: HogConfig | None = None,
) -> HOGVisualization:
    """Render a HOG visualisation image.

    Bright pixels correspond to strong gradients in the corresponding
    orientation bin.

    Parameters
    ----------
    image : np.ndarray
        Input image (HWC format, any channel count).
    config : HogConfig, optional
        HOG parameters (backends other than scikit-image are converted to
        skimage for visualisation).

    Returns
    -------
    HOGVisualization
        A dataclass with ``.image`` (uint8, 0–255) and ``.original_shape``.

    Example
    -------
    >>> vis = visualize_hog(image)
    >>> vis.image.shape
    (380, 380)
    """
    cfg = config or _DEFAULT_CFG
    gray = _to_gray(image)
    h, w = gray.shape

    _, hog_image = sk_hog(
        gray,
        orientations=cfg.orientations,
        pixels_per_cell=cfg.pixels_per_cell,
        cells_per_block=cfg.cells_per_block,
        block_norm=cfg.block_norm,
        transform_sqrt=cfg.transform_sqrt,
        feature_vector=True,
        visualize=True,
    )

    hog_image = exposure.rescale_intensity(hog_image, in_range=(0, hog_image.max()))
    hog_image = (hog_image * 255).astype(np.uint8)
    hog_image = cv2.resize(hog_image, (w, h), interpolation=cv2.INTER_LINEAR)

    return HOGVisualization(image=hog_image, original_shape=(h, w))
