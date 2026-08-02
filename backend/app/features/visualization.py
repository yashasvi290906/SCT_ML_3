from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from app.config.dataset import dataset_config
from app.features.hog import HogConfig, extract_hog, visualize_hog
from app.preprocessing import PreprocessingPipeline

logger = logging.getLogger(__name__)

# ── Sampling ───────────────────────────────────────────────────────────

SAMPLE_STRATEGIES = Literal["one_per_breed", "fixed_count", "percentage"]


@dataclass
class SampleSpec:
    strategy: SAMPLE_STRATEGIES = "one_per_breed"
    count: int = 1
    percentage: float = 0.05
    seed: int = 42


# ── Per-image result ───────────────────────────────────────────────────

@dataclass
class ImageVizResult:
    breed: str
    filename: str
    original_shape: tuple[int, int]
    preprocessed_shape: tuple[int, int]
    hog_vector_shape: tuple[int, int]
    hog_vector_dtype: str
    hog_min: float
    hog_max: float
    hog_mean: float
    hog_std: float
    hog_norm: float
    hog_nonzero: int
    hog_sparsity: float
    hog_config: dict[str, object]
    preprocess_steps: list[str]
    saved_path: str


@dataclass
class VisualizationReport:
    total_breeds: int
    total_samples: int
    samples: list[ImageVizResult]
    warnings: list[str] = field(default_factory=list)
    generated_at: str = ""


# ── Image loading ──────────────────────────────────────────────────────

def _load_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def _bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# ── Sample selection ───────────────────────────────────────────────────

def _collect_organized_images(dataset_dir: Path) -> list[tuple[str, str, Path]]:
    """Return ``[(breed_name, species, path)]`` for every image in the dataset."""
    images: list[tuple[str, str, Path]] = []
    for species_dir in ("cats", "dogs"):
        spath = dataset_dir / species_dir
        if not spath.is_dir():
            continue
        for breed_dir in sorted(spath.iterdir()):
            if not breed_dir.is_dir():
                continue
            for img_path in sorted(breed_dir.iterdir()):
                if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                images.append((breed_dir.name, species_dir.rstrip("s"), img_path))
    return images


def _select_samples(
    images: list[tuple[str, str, Path]],
    spec: SampleSpec,
) -> list[tuple[str, str, Path]]:
    rng = random.Random(spec.seed)

    if spec.strategy == "one_per_breed":
        by_breed: dict[str, list[tuple[str, str, Path]]] = {}
        for entry in images:
            by_breed.setdefault(entry[0], []).append(entry)
        return [rng.choice(v) for v in by_breed.values()]

    if spec.strategy == "fixed_count":
        return rng.sample(images, min(spec.count, len(images)))

    if spec.strategy == "percentage":
        k = max(1, int(len(images) * spec.percentage))
        return rng.sample(images, min(k, len(images)))

    return images


# ── Composite image builder ────────────────────────────────────────────

_COL_WIDTH = 380
_COL_GAP = 8
_LABEL_H = 28
_COLORS = {
    "original": (52, 152, 219),
    "preprocessed": (46, 204, 113),
    "hog": (155, 89, 182),
}


def _to_3channel(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def _make_composite(
    original: np.ndarray,
    preprocessed: np.ndarray,
    hog_viz: np.ndarray,
) -> np.ndarray:
    hog_viz = _to_3channel(hog_viz)
    h = max(original.shape[0], preprocessed.shape[0], hog_viz.shape[0])
    w = _COL_WIDTH

    def _resize(img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

    def _label(img: np.ndarray, text: str, color: tuple[int, int, int]) -> np.ndarray:
        bar = np.full((_LABEL_H, w, 3), color, dtype=np.uint8)
        cv2.putText(bar, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return np.vstack([bar, img])

    cols = [
        _label(_resize(original), "Original", _COLORS["original"]),
        _label(_resize(preprocessed), "Preprocessed", _COLORS["preprocessed"]),
        _label(_resize(hog_viz), "HOG", _COLORS["hog"]),
    ]

    gap = np.full((h + _LABEL_H, _COL_GAP, 3), 40, dtype=np.uint8)
    composite = cols[0]
    for col in cols[1:]:
        composite = np.hstack([composite, gap, col])
    return composite


# ── Stats computation ──────────────────────────────────────────────────

def _compute_hog_stats(vec: np.ndarray) -> dict[str, float | int]:
    return {
        "min": float(vec.min()),
        "max": float(vec.max()),
        "mean": float(vec.mean()),
        "std": float(vec.std()),
        "norm": float(np.linalg.norm(vec)),
        "nonzero": int(np.count_nonzero(vec)),
        "sparsity": float(1.0 - np.count_nonzero(vec) / vec.size),
    }


# ── Main visualizer ────────────────────────────────────────────────────

class FeatureVisualizer:
    """Generate HOG feature visualisation samples for debugging and demos.

    Usage::

        viz = FeatureVisualizer(dataset_dir="datasets/raw", output_dir="artifacts/feature_visualization")
        report = viz.run()
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        output_dir: str | Path = "artifacts/feature_visualization",
        preprocessing: PreprocessingPipeline | None = None,
        hog_config: HogConfig | None = None,
        sample_spec: SampleSpec | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.preprocessing = preprocessing or PreprocessingPipeline(target_size=dataset_config.IMAGE_SIZE)
        self.hog_config = hog_config or HogConfig()
        self.sample_spec = sample_spec or SampleSpec()

    def run(self) -> VisualizationReport:
        self.output_dir.mkdir(parents=True, exist_ok=True)

        images = _collect_organized_images(self.dataset_dir)
        if not images:
            raise RuntimeError(f"No images found under {self.dataset_dir}")

        samples = _select_samples(images, self.sample_spec)
        logger.info("Selected %d samples from %d total images", len(samples), len(images))

        preproc_steps = [n for n, _ in self.preprocessing.build()]
        results: list[ImageVizResult] = []
        warnings: list[str] = []

        for breed, species, img_path in samples:
            safe_name = f"{species}_{breed.replace(' ', '_')}_{img_path.stem}"
            out_path = self.output_dir / f"{safe_name}.jpg"

            try:
                original = _load_image(img_path)
                preprocessed = self.preprocessing(original)

                hog_desc = extract_hog(preprocessed, config=self.hog_config)
                hog_vis = visualize_hog(preprocessed, config=self.hog_config)
                stats = _compute_hog_stats(hog_desc.vector)

                composite = _make_composite(
                    _bgr_to_rgb(original),
                    _bgr_to_rgb(preprocessed),
                    hog_vis.image,
                )
                cv2.imwrite(str(out_path), cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))

                results.append(
                    ImageVizResult(
                        breed=breed,
                        filename=img_path.name,
                        original_shape=(original.shape[0], original.shape[1]),
                        preprocessed_shape=(preprocessed.shape[0], preprocessed.shape[1]),
                        hog_vector_shape=(hog_desc.vector.shape[0],),
                        hog_vector_dtype=str(hog_desc.vector.dtype),
                        hog_min=stats["min"],
                        hog_max=stats["max"],
                        hog_mean=stats["mean"],
                        hog_std=stats["std"],
                        hog_norm=stats["norm"],
                        hog_nonzero=stats["nonzero"],
                        hog_sparsity=stats["sparsity"],
                        hog_config={
                            "orientations": hog_desc.config.orientations,
                            "pixels_per_cell": list(hog_desc.config.pixels_per_cell),
                            "cells_per_block": list(hog_desc.config.cells_per_block),
                            "block_norm": hog_desc.config.block_norm,
                            "backend": hog_desc.config.backend.value,
                        },
                        preprocess_steps=preproc_steps,
                        saved_path=str(out_path.relative_to(self.output_dir.parent)),
                    )
                )
                logger.debug("Saved %s", out_path.name)

            except Exception as exc:
                msg = f"Failed to process {breed}/{img_path.name}: {exc}"
                warnings.append(msg)
                logger.warning(msg)

        unique_breeds = len({r.breed for r in results})
        report = VisualizationReport(
            total_breeds=unique_breeds,
            total_samples=len(results),
            samples=results,
            warnings=warnings,
            generated_at=datetime.utcnow().isoformat() + "Z",
        )
        self._write_report(report)
        return report

    def _write_report(self, report: VisualizationReport) -> None:
        lines: list[str] = [
            "# Feature Visualization Report",
            "",
            f"**Generated at:** {report.generated_at}",
            "",
            "---",
            "",
            "## Summary",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Breeds Sampled | {report.total_breeds} |",
            f"| Total Samples | {report.total_samples} |",
            f"| Warnings | {len(report.warnings)} |",
            "",
            "## HOG Configuration",
            "",
            "| Parameter | Value |",
            "|---|---|",
        ]
        if report.samples:
            cfg = report.samples[0].hog_config
            for k, v in cfg.items():
                lines.append(f"| {k} | {v} |")
            lines.extend([
                "",
                "## Preprocessing Steps",
                "",
            ])
            for step in report.samples[0].preprocess_steps:
                lines.append(f"- {step}")

        if report.samples:
            lines.extend([
                "",
                "## Per-Sample Results",
                "",
                "| Breed | File | Original Size | HOG Vector | Sparsity | Image |",
                "|---|---|---|---|---|---|",
            ])
            for s in report.samples:
                orig = f"{s.original_shape[0]}x{s.original_shape[1]}"
                hog_dim = f"{s.hog_vector_shape[0]}"
                lines.append(
                    f"| {s.breed} | {s.filename} | {orig} | {hog_dim} | "
                    f"{s.hog_sparsity:.2%} | ![]({s.saved_path}) |"
                )

        if report.samples:
            lines.extend([
                "",
                "## Feature Statistics (Aggregated)",
                "",
                "| Statistic | Min | Max | Mean | Std |",
                "|---|---|---|---|---|",
            ])
            mins = [s.hog_min for s in report.samples]
            maxs = [s.hog_max for s in report.samples]
            means = [s.hog_mean for s in report.samples]
            stds = [s.hog_std for s in report.samples]
            lines.append(
                f"| Per-sample | {min(mins):.4f} | {max(maxs):.4f} | "
                f"{sum(means)/len(means):.4f} | {sum(stds)/len(stds):.4f} |"
            )

        if report.warnings:
            lines.extend(["", "## Warnings", ""])
            for w in report.warnings:
                lines.append(f"- {w}")

        report_path = self.output_dir / "visualization_report.md"
        report_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Report written to %s", report_path)
