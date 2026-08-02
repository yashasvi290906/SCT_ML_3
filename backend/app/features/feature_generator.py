from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from app.config.dataset import dataset_config
from app.features.hog import HogConfig, extract_hog
from app.preprocessing import PreprocessingPipeline

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png"}


# ── Data structures ────────────────────────────────────────────────────

@dataclass
class FeatureGenerationReport:
    n_samples: int = 0
    n_features: int = 0
    n_breeds: int = 0
    n_skipped: int = 0
    n_failed: int = 0
    skipped_files: list[str] = field(default_factory=list)
    failed_files: list[str] = field(default_factory=list)
    breed_counts: dict[str, int] = field(default_factory=dict)
    cat_images: int = 0
    dog_images: int = 0
    elapsed_seconds: float = 0.0
    feature_dim: int = 0
    hog_config: dict[str, object] = field(default_factory=dict)
    preprocessing: dict[str, object] = field(default_factory=dict)
    output_dir: str = ""
    generated_at: str = ""
    train_count: int = 0
    test_count: int = 0


# ── Image validation ───────────────────────────────────────────────────

def _is_valid_image(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        header = path.read_bytes()[:8]
    except (OSError, PermissionError):
        return False
    if header[:2] == b"\xff\xd8":
        return True
    if header[:8] == b"\x89PNG\r\n\x1a\n":
        return True
    return False


# ── Image collection ───────────────────────────────────────────────────

def _collect_organized_images(dataset_dir: Path) -> list[tuple[Path, str, str]]:
    images: list[tuple[Path, str, str]] = []
    for species_dir_name, species_label in [("cats", "cat"), ("dogs", "dog")]:
        spath = dataset_dir / species_dir_name
        if not spath.is_dir():
            logger.warning("Species directory not found: %s", spath)
            continue
        for breed_dir in sorted(spath.iterdir()):
            if not breed_dir.is_dir():
                continue
            breed_name = breed_dir.name
            for img_path in sorted(breed_dir.iterdir()):
                if not img_path.is_file():
                    continue
                if img_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                images.append((img_path, breed_name, species_label))
    return images


# ── Main generator ─────────────────────────────────────────────────────

def generate_feature_dataset(
    dataset_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    preprocessing: PreprocessingPipeline | None = None,
    hog_config: HogConfig | None = None,
    max_samples: int | None = None,
) -> FeatureGenerationReport:
    """Run the full feature generation pipeline.

    Workflow
    --------
    1. Collect all images from the organised dataset (folder-derived breed names)
    2. Validate each image (magic bytes)
    3. Preprocess using ``PreprocessingPipeline``
    4. Extract HOG features using ``extract_hog``
    5. Encode breed labels with ``LabelEncoder``
    6. Save ``features.npy``, ``labels.npy``, ``label_encoder.pkl``,
       ``feature_metadata.json``, ``feature_statistics.json``
    7. Generate ``feature_generation_report.md``
    """
    cfg = dataset_config
    dataset = Path(dataset_dir or cfg.RAW_DIR).resolve()
    output = Path(output_dir or cfg.PROCESSED_DIR).resolve()
    output.mkdir(parents=True, exist_ok=True)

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

    start = time.perf_counter()

    # ── Collect images ────────────────────────────────────────────────
    logger.info("Collecting images from %s", dataset)
    images = _collect_organized_images(dataset)
    if not images:
        logger.error("No valid images found in %s", dataset)
        return FeatureGenerationReport(output_dir=str(output))

    if max_samples is not None and max_samples < len(images):
        images = images[:max_samples]
    total = len(images)
    logger.info("Found %d images", total)

    # ── Build breed index ─────────────────────────────────────────────
    breed_names = sorted({b for _, b, _ in images})
    label_encoder = LabelEncoder()
    label_encoder.fit(breed_names)
    n_breeds = len(breed_names)

    # ── Determine feature dimension from first valid image ────────────
    feature_dim: int = 0
    for img_path, breed_name, species in images:
        if not _is_valid_image(img_path):
            continue
        probe = cv2.imread(str(img_path))
        if probe is None:
            continue
        try:
            probe = preprocessing(probe)
            hog = extract_hog(probe, config=hog_config)
            feature_dim = hog.vector.shape[0]
            break
        except Exception:
            continue

    if feature_dim == 0:
        logger.error("Could not determine feature dimension — no valid images")
        return FeatureGenerationReport(output_dir=str(output))

    # ── Process all images, writing directly to memmap ────────────────
    skipped: list[str] = []
    failed: list[str] = []
    breed_counts: dict[str, int] = {b: 0 for b in breed_names}
    cat_count = 0
    dog_count = 0

    features_path = output / "features.npy"
    labels_path = output / "labels.npy"
    encoder_path = output / "label_encoder.pkl"
    metadata_path = output / "feature_metadata.json"
    statistics_path = output / "feature_statistics.json"

    fp = np.memmap(str(features_path), dtype=np.float32, mode="w+", shape=(len(images), feature_dim))
    label_array = np.empty(len(images), dtype=np.int32)
    row = 0

    for img_path, breed_name, species in tqdm(images, desc="Extracting features", unit="img"):
        if not _is_valid_image(img_path):
            skipped.append(str(img_path.relative_to(dataset)))
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            skipped.append(str(img_path.relative_to(dataset)))
            continue
        try:
            img = preprocessing(img)
            desc = extract_hog(img, config=hog_config)
            fp[row, :] = desc.vector.astype(np.float32)
            label_idx = label_encoder.transform([breed_name])[0]
            label_array[row] = label_idx
            breed_counts[breed_name] = breed_counts.get(breed_name, 0) + 1
            if species == "cat":
                cat_count += 1
            else:
                dog_count += 1
            row += 1
        except Exception as exc:
            logger.warning("Failed to process %s: %s", img_path, exc)
            failed.append(str(img_path.relative_to(dataset)))

    fp.flush()
    del fp

    n_samples = row
    n_features = feature_dim
    n_skipped = len(skipped)
    n_failed = len(failed)
    elapsed = time.perf_counter() - start

    np.save(str(labels_path), label_array[:n_samples])
    joblib.dump(label_encoder, str(encoder_path))

    # ── Metadata ──────────────────────────────────────────────────────
    timestamp = datetime.utcnow().isoformat() + "Z"
    metadata = {
        "dataset": cfg.SOURCE_NAME,
        "generated_at": timestamp,
        "n_samples": n_samples,
        "n_features": n_features,
        "feature_dim": n_features,
        "n_breeds": n_breeds,
        "breeds": breed_names,
        "breed_to_idx": {b: int(label_encoder.transform([b])[0]) for b in breed_names},
        "idx_to_breed": {int(i): b for i, b in enumerate(breed_names)},
        "cat_images": cat_count,
        "dog_images": dog_count,
        "n_skipped": n_skipped,
        "n_failed": n_failed,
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
        "output_files": {
            "features": str(features_path.name),
            "labels": str(labels_path.name),
            "label_encoder": str(encoder_path.name),
            "metadata": str(metadata_path.name),
            "statistics": str(statistics_path.name),
        },
        "elapsed_seconds": round(elapsed, 2),
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # ── Statistics (read from memmap in chunks) ───────────────────────
    fm = np.memmap(str(features_path), dtype=np.float32, mode="r", shape=(n_samples, n_features))
    chunk_size = 1024
    running_min = np.full(n_features, np.inf, dtype=np.float32)
    running_max = np.full(n_features, -np.inf, dtype=np.float32)
    running_sum = np.zeros(n_features, dtype=np.float64)
    running_sum_sq = np.zeros(n_features, dtype=np.float64)
    global_min = np.inf
    global_max = -np.inf
    global_sum = 0.0
    global_sum_sq = 0.0
    nonzero_total = 0

    for start_idx in range(0, n_samples, chunk_size):
        end_idx = min(start_idx + chunk_size, n_samples)
        chunk = fm[start_idx:end_idx]
        running_min = np.minimum(running_min, chunk.min(axis=0))
        running_max = np.maximum(running_max, chunk.max(axis=0))
        running_sum += chunk.sum(axis=0).astype(np.float64)
        running_sum_sq += (chunk ** 2).sum(axis=0).astype(np.float64)
        global_min = min(global_min, float(chunk.min()))
        global_max = max(global_max, float(chunk.max()))
        global_sum += float(chunk.sum())
        global_sum_sq += float((chunk ** 2).sum())
        nonzero_total += int(np.count_nonzero(chunk))
    del fm

    total_elements = n_samples * n_features
    sparsity = 1.0 - nonzero_total / total_elements
    global_mean = global_sum / total_elements
    global_var = global_sum_sq / total_elements - global_mean ** 2
    global_std = np.sqrt(max(global_var, 0))

    stats = {
        "shape": [n_samples, n_features],
        "dtype": "float32",
        "min": global_min,
        "max": global_max,
        "mean": global_mean,
        "std": global_std,
        "sparsity": sparsity,
        "per_feature_summary": {
            "min": float(running_min.min()),
            "max": float(running_max.max()),
            "mean": float(running_sum.sum() / total_elements),
        },
        "generated_at": timestamp,
        "label_distribution": {
            breed_names[i]: int(count) for i, count in enumerate(
                np.bincount(label_array, minlength=n_breeds).tolist()
            )
        },
    }
    with open(statistics_path, "w") as f:
        json.dump(stats, f, indent=2)

    logger.info(
        "Saved %d samples x %d features (%d breeds) in %.1fs",
        n_samples, n_features, n_breeds, elapsed,
    )

    # ── Report ────────────────────────────────────────────────────────
    report = FeatureGenerationReport(
        n_samples=n_samples,
        n_features=n_features,
        n_breeds=n_breeds,
        n_skipped=n_skipped,
        n_failed=n_failed,
        skipped_files=skipped,
        failed_files=failed,
        breed_counts=dict(sorted(breed_counts.items())),
        cat_images=cat_count,
        dog_images=dog_count,
        elapsed_seconds=elapsed,
        feature_dim=n_features,
        hog_config={
            "orientations": hog_config.orientations,
            "pixels_per_cell": list(hog_config.pixels_per_cell),
            "cells_per_block": list(hog_config.cells_per_block),
            "block_norm": hog_config.block_norm,
            "transform_sqrt": hog_config.transform_sqrt,
            "backend": hog_config.backend.value,
        },
        preprocessing={
            "target_size": list(preprocessing.target_size),
            "use_grayscale": preprocessing.use_grayscale,
            "use_hist_equal": preprocessing.use_hist_equal,
            "denoise_strength": preprocessing.denoise_strength,
        },
        output_dir=str(output),
        generated_at=timestamp,
    )
    _write_report(report)
    return report


def _write_report(report: FeatureGenerationReport) -> None:
    output = Path(report.output_dir)
    lines: list[str] = [
        "# Feature Generation Report",
        "",
        f"**Generated at:** {report.generated_at}",
        "",
        "---",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total Samples | {report.n_samples} |",
        f"| Feature Dimension | {report.n_features} |",
        f"| Number of Breeds | {report.n_breeds} |",
        f"| Cat Images | {report.cat_images} |",
        f"| Dog Images | {report.dog_images} |",
        f"| Skipped Images | {report.n_skipped} |",
        f"| Failed Images | {report.n_failed} |",
        f"| Processing Time | {report.elapsed_seconds:.2f}s |",
        "",
        "## HOG Configuration",
        "",
        "| Parameter | Value |",
        "|---|---|",
    ]
    for k, v in report.hog_config.items():
        lines.append(f"| {k} | {v} |")

    lines.extend([
        "",
        "## Preprocessing",
        "",
        "| Step | Value |",
        "|---|---|",
    ])
    for k, v in report.preprocessing.items():
        lines.append(f"| {k} | {v} |")

    lines.extend([
        "",
        "## Images Per Breed",
        "",
        "| Breed | Count |",
        "|---|---|",
    ])
    for breed, count in sorted(report.breed_counts.items()):
        lines.append(f"| {breed} | {count} |")

    if report.skipped_files:
        lines.extend(["", "## Skipped Images", ""])
        for f in report.skipped_files[:30]:
            lines.append(f"- {f}")
        if len(report.skipped_files) > 30:
            lines.append(f"- *... and {len(report.skipped_files) - 30} more*")

    if report.failed_files:
        lines.extend(["", "## Failed Images", ""])
        for f in report.failed_files[:30]:
            lines.append(f"- {f}")
        if len(report.failed_files) > 30:
            lines.append(f"- *... and {len(report.failed_files) - 30} more*")

    if report.n_skipped == 0 and report.n_failed == 0:
        lines.extend([
            "",
            "## Result",
            "",
            "**SUCCESS** — All images processed without errors.",
        ])

    report_path = output / "feature_generation_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report written to %s", report_path)
