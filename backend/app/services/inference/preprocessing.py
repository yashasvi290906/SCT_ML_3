"""Configurable image preprocessing pipeline.

Supports JPEG/PNG/WEBP/BMP/TIFF decoding, EXIF orientation correction,
grayscale/RGBA/palette → RGB conversion, the same resize+center-crop +
normalization math used at training time, and strict input validation.

The tensor produced for an image is bit-identical to the legacy
``torchvision.transforms`` pipeline (``Resize(size+32, BICUBIC) →
CenterCrop(size) → ToTensor → Normalize``) because the same PIL BICUBIC
resampling and the same normalization constants are used.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.services.inference.exceptions import InvalidImage, UnsupportedFormat
from app.services.inference.utils import detect_format, format_from_path, format_from_filename

logger = logging.getLogger(__name__)

MIN_IMAGE_SIZE = 32
MAX_IMAGE_SIZE = 4096
MAX_IMAGE_PIXELS = 25_000_000  # safety cap beyond dimension checks


@dataclass
class PreprocessingConfig:
    """Tunables for the preprocessing pipeline."""

    image_size: tuple[int, int] = (380, 380)
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    apply_exif_orientation: bool = True
    min_side: int = MIN_IMAGE_SIZE
    max_side: int = MAX_IMAGE_SIZE
    max_pixels: int = MAX_IMAGE_PIXELS
    supported_formats: tuple[str, ...] = ("JPEG", "PNG", "WEBP", "BMP", "TIFF")
    resize_method: int = Image.BICUBIC


@dataclass
class PreprocessedImage:
    """One decoded and validated image, plus provenance."""

    tensor: np.ndarray          # (3, H, W) float32, normalized, model-ready
    pil_image: Image.Image      # RGB PIL image at model input resolution
    original_size: tuple[int, int]  # (width, height) of the decoded source
    format: str | None          # e.g. "JPEG"
    source_mode: str            # original PIL mode before conversion

    def batched(self) -> np.ndarray:
        return self.tensor[None, ...]


class PreprocessingPipeline:
    """Stateless (reusable) pipeline; config is frozen per instance."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()
        if self.config.image_size[0] != self.config.image_size[1]:
            raise ValueError("Only square image sizes are supported")
        self._resize_size = self.config.image_size[0] + 32

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------

    def from_bytes(self, data: bytes) -> PreprocessedImage:
        if not data:
            raise InvalidImage("Empty image payload")
        detected = detect_format(data)
        if detected is not None and detected not in self.config.supported_formats:
            raise UnsupportedFormat(f"Unsupported format '{detected}'")
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except UnidentifiedImageError as exc:
            raise InvalidImage(f"Corrupt or unrecognized image data: {exc}") from exc
        except OSError as exc:
            raise InvalidImage(f"Failed to read image data: {exc}") from exc
        return self._process_pil(img, detected)

    def from_path(self, path: str | Path) -> PreprocessedImage:
        image_path = Path(path)
        if not image_path.is_file():
            raise InvalidImage(f"Image file not found: {image_path}")
        fmt = format_from_path(image_path)
        if fmt is not None and fmt not in self.config.supported_formats:
            raise UnsupportedFormat(f"Unsupported format '{fmt}' for {image_path.name}")
        try:
            img = Image.open(image_path)
            img.load()
        except UnidentifiedImageError as exc:
            raise InvalidImage(f"Corrupt image file '{image_path}': {exc}") from exc
        except OSError as exc:
            raise InvalidImage(f"Failed to read '{image_path}': {exc}") from exc
        return self._process_pil(img, fmt)

    def from_pil(self, image: Image.Image, image_format: str | None = None) -> PreprocessedImage:
        if image is None:
            raise InvalidImage("Image is None")
        return self._process_pil(image, image_format)

    def from_numpy(
        self,
        array: np.ndarray,
        color_order: str = "rgb",
        image_format: str | None = None,
    ) -> PreprocessedImage:
        """Convert a numpy array (uint8) to a PreprocessedImage.

        ``color_order`` is "rgb" (PIL convention) or "bgr" (OpenCV
        convention); the pipeline always produces RGB tensors.
        """
        if array is None or not isinstance(array, np.ndarray):
            raise InvalidImage("Image must be a numpy array")
        if array.dtype != np.uint8:
            raise InvalidImage(f"Image dtype must be uint8, got {array.dtype}")
        if array.ndim == 2:
            array = np.stack([array] * 3, axis=-1)
        elif array.ndim != 3:
            raise InvalidImage(f"Image has {array.ndim} dimensions, expected 2 or 3")
        self._validate_dims(array.shape[1], array.shape[0])
        channels = array.shape[2]
        if channels not in (1, 3, 4):
            raise UnsupportedFormat(f"Unsupported channel count: {channels}")
        if color_order.lower() == "bgr" and channels == 3:
            array = array[:, :, ::-1]
        img = Image.fromarray(array)
        return self._process_pil(img, image_format)

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------

    def _process_pil(self, img: Image.Image, image_format: str | None) -> PreprocessedImage:
        source_mode = img.mode
        if self.config.apply_exif_orientation:
            img = ImageOps.exif_transpose(img)
        original_size = (img.width, img.height)
        img = self._convert_to_rgb(img)
        self._validate_dims(img.width, img.height)
        img = self._resize_and_crop(img)
        tensor = self._to_normalized_tensor(img)
        return PreprocessedImage(
            tensor=tensor,
            pil_image=img,
            original_size=original_size,
            format=image_format,
            source_mode=source_mode,
        )

    def _convert_to_rgb(self, img: Image.Image) -> Image.Image:
        if img.mode == "RGB":
            return img
        if img.mode in ("RGBA", "LA", "P", "CMYK", "YCbCr", "LAB", "HSV", "I", "F"):
            return img.convert("RGB")
        if img.mode == "L":
            return img.convert("RGB")
        raise UnsupportedFormat(f"Cannot convert image mode '{img.mode}' to RGB")

    def _validate_dims(self, width: int, height: int) -> None:
        if width < self.config.min_side or height < self.config.min_side:
            raise InvalidImage(
                f"Image too small ({width}x{height}), minimum {self.config.min_side}px per side"
            )
        if width > self.config.max_side or height > self.config.max_side:
            raise InvalidImage(
                f"Image too large ({width}x{height}), maximum {self.config.max_side}px per side"
            )
        if width * height > self.config.max_pixels:
            raise InvalidImage(
                f"Image has too many pixels ({width * height:,}), "
                f"maximum {self.config.max_pixels:,}"
            )

    def _resize_and_crop(self, img: Image.Image) -> Image.Image:
        """Replicate ``Resize(size+32, BICUBIC)`` → ``CenterCrop(size)``.

        torchvision's scalar Resize scales the *smaller* edge to the target
        and derives the other edge by truncation, preserving aspect ratio.
        """
        w, h = img.size
        size = self.config.image_size[0]
        if w <= h:
            new_w, new_h = self._resize_size, int(self._resize_size * h / w)
        else:
            new_h, new_w = self._resize_size, int(self._resize_size * w / h)
        img = img.resize((new_w, new_h), self.config.resize_method)
        left = (new_w - size) // 2
        top = (new_h - size) // 2
        return img.crop((left, top, left + size, top + size))

    def _to_normalized_tensor(self, img: Image.Image) -> np.ndarray:
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr -= np.asarray(self.config.mean, dtype=np.float32)
        arr /= np.asarray(self.config.std, dtype=np.float32)
        return np.transpose(arr, (2, 0, 1))

    # ------------------------------------------------------------------
    # Batch helpers
    # ------------------------------------------------------------------

    def batch(
        self,
        images: list[PreprocessedImage],
    ) -> np.ndarray:
        """Stack per-image tensors into a (B, 3, H, W) batch."""
        if not images:
            raise InvalidImage("Cannot batch an empty list of images")
        return np.stack([img.tensor for img in images], axis=0)

    def from_bytes_list(self, payloads: list[bytes]) -> list[PreprocessedImage]:
        return [self.from_bytes(p) for p in payloads]
