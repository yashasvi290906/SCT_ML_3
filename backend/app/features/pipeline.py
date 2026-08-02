"""Feature generation pipeline.

Orchestrates: raw images → preprocessing → HOG → feature matrix + labels.

Usage:
    from app.features.pipeline import generate_features

    result = generate_features()
    print(f"Saved {result.n_samples} samples x {result.n_features} features")
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from app.config.dataset import dataset_config
from app.features.hog import HogConfig, extract_hog
from app.preprocessing import PreprocessingPipeline, build_pipeline

logger = logging.getLogger(__name__)

BREED_INDEX_RE = re.compile(r"^(.+)_(\d+)\.\w+$")


@dataclass
class FeatureGenerationResult:
    """Result metadata from a feature generation run."""

    n_samples: int = 0
    n_features: int = 0
    n_breeds: int = 0
    n_skipped: int = 0
    breed_to_idx: dict[str, int] = field(default_factory=dict)
    idx_to_breed: dict[int, str] = field(default_factory=dict)
    output_dir: str = ""
    elapsed_seconds: float = 0.0
    features_path: str = ""
    labels_path: str = ""
    metadata_path: str = ""


def _collect_images(cfg=dataset_config) -> list[tuple[Path, str]]:
    """Walk raw/ and return (image_path, breed_name) pairs."""
    items: list[tuple[Path, str]] = []
    for subdir in ("cats", "dogs"):
        search_dir = cfg.RAW_DIR / subdir
        if not search_dir.is_dir():
            logger.warning("Directory not found: %s", search_dir)
            continue
        for fpath in sorted(search_dir.rglob("*")):
            if not fpath.is_file():
                continue
            if fpath.suffix.lower() not in cfg.SUPPORTED_FORMATS:
                continue
            m = BREED_INDEX_RE.match(fpath.name)
            if m is None:
                continue
            breed_name = m.group(1)
            items.append((fpath, breed_name))
    return items


def generate_features(
    preprocessing: PreprocessingPipeline | None = None,
    hog_config: HogConfig | None = None,
    output_dir: Path | None = None,
    max_samples: int | None = None,
) -> FeatureGenerationResult:
    """Run the full feature generation pipeline.

    Steps
    -----
    1. Collect all valid images from ``datasets/raw/{cats,dogs}/``.
    2. For each image: load → preprocess (resize + optional steps) → HOG.
    3. Build feature matrix ``(n_samples, n_features)`` and label vector.
    4. Save ``features.npy``, ``labels.npy``, ``metadata.json`` to *output_dir*.

    Parameters
    ----------
    preprocessing : PreprocessingPipeline, optional
        Image preprocessing steps.  Defaults to resize-only (``target_size``
        from ``dataset_config.IMAGE_SIZE``).  Preprocessing must *not*
        normalise (HOG needs raw pixel intensities).
    hog_config : HogConfig, optional
        HOG extraction parameters.  Defaults to ``HogConfig()``.
    output_dir : Path, optional
        Where to save the generated feature files.  Defaults to
        ``dataset_config.PROCESSED_DIR``.
    max_samples : int, optional
        Limit processing to *max_samples* images (useful for testing).

    Returns
    -------
    FeatureGenerationResult
        Metadata and paths of the saved files.
    """
    cfg = dataset_config
    start = time.perf_counter()

    if preprocessing is None:
        preprocessing = PreprocessingPipeline(
            target_size=cfg.IMAGE_SIZE,
            use_grayscale=False,
            use_hist_equal=False,
            denoise_strength=None,
            normalize_mean=None,
            normalize_std=None,
        )
    if hog_config is None:
        hog_config = HogConfig()
    output = output_dir or cfg.PROCESSED_DIR
    output.mkdir(parents=True, exist_ok=True)

    logger.info("Collecting images from %s", cfg.RAW_DIR)
    images = _collect_images(cfg)
    if not images:
        logger.warning("No valid images found in %s", cfg.RAW_DIR)
        return FeatureGenerationResult(output_dir=str(output))

    if max_samples is not None and max_samples < len(images):
        images = images[:max_samples]

    # ── Build breed index ────────────────────────────────────────────
    unique_breeds = sorted({b for _, b in images})
    breed_to_idx = {b: i for i, b in enumerate(unique_breeds)}
    idx_to_breed = {i: b for b, i in breed_to_idx.items()}
    n_breeds = len(unique_breeds)
    logger.info("Found %d images across %d breeds", len(images), n_breeds)

    # ── Process every image ──────────────────────────────────────────
    features: list[np.ndarray] = []
    labels: list[int] = []
    skipped = 0

    for fpath, breed_name in tqdm(images, desc="Extracting features", unit="img"):
        img = cv2.imread(str(fpath))
        if img is None:
            logger.debug("Skipping unreadable: %s", fpath)
            skipped += 1
            continue

        img = preprocessing(img)
        desc = extract_hog(img, config=hog_config)
        features.append(desc.vector)
        labels.append(breed_to_idx[breed_name])

    # ── Build arrays ─────────────────────────────────────────────────
    if not features:
        logger.error("No features extracted — aborting.")
        return FeatureGenerationResult(
            n_breeds=n_breeds,
            n_skipped=skipped,
            output_dir=str(output),
        )

    feature_matrix = np.stack(features, axis=0)
    label_array = np.array(labels, dtype=np.int32)

    n_samples, n_features = feature_matrix.shape
    elapsed = time.perf_counter() - start

    features_path = output / "features.npy"
    labels_path = output / "labels.npy"
    metadata_path = output / "metadata.json"

    np.save(str(features_path), feature_matrix)
    np.save(str(labels_path), label_array)

    metadata = {
        "n_samples": n_samples,
        "n_features": n_features,
        "n_breeds": n_breeds,
        "n_skipped": skipped,
        "breed_to_idx": breed_to_idx,
        "idx_to_breed": {str(k): v for k, v in idx_to_breed.items()},
        "preprocessing": {
            "target_size": list(preprocessing.target_size),
            "use_grayscale": preprocessing.use_grayscale,
            "use_hist_equal": preprocessing.use_hist_equal,
            "denoise_strength": preprocessing.denoise_strength,
        },
        "hog_config": {
            "orientations": hog_config.orientations,
            "pixels_per_cell": list(hog_config.pixels_per_cell),
            "cells_per_block": list(hog_config.cells_per_block),
            "block_norm": hog_config.block_norm,
            "transform_sqrt": hog_config.transform_sqrt,
            "backend": hog_config.backend.value,
        },
        "dataset": {
            "source": cfg.SOURCE_NAME,
            "total_expected": cfg.NUM_IMAGES,
        },
        "elapsed_seconds": round(elapsed, 2),
        "output_dir": str(output),
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(
        "Saved %d samples x %d features (%d breeds) in %.1fs",
        n_samples, n_features, n_breeds, elapsed,
    )

    return FeatureGenerationResult(
        n_samples=n_samples,
        n_features=n_features,
        n_breeds=n_breeds,
        n_skipped=skipped,
        breed_to_idx=breed_to_idx,
        idx_to_breed=idx_to_breed,
        output_dir=str(output),
        elapsed_seconds=elapsed,
        features_path=str(features_path),
        labels_path=str(labels_path),
        metadata_path=str(metadata_path),
    )


def load_features(output_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load previously saved feature matrix, labels, and metadata.

    Returns
    -------
    (feature_matrix, label_array, metadata_dict)

    Raises FileNotFoundError if any file is missing.
    """
    out = output_dir or dataset_config.PROCESSED_DIR
    features = np.load(str(out / "features.npy"))
    labels = np.load(str(out / "labels.npy"))
    with open(out / "metadata.json") as f:
        metadata = json.load(f)
    return features, labels, metadata
