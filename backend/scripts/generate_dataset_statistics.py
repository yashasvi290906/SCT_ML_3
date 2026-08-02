#!/usr/bin/env python3
"""Generate comprehensive dataset analytics after feature extraction.

Produces:
  - datasets/metadata/dataset_statistics.json
  - datasets/metadata/feature_statistics.json
  - datasets/metadata/breed_distribution.png
  - datasets/metadata/species_distribution.png
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

_app_dir = Path(__file__).resolve().parent.parent
if str(_app_dir) not in sys.path:
    sys.path.insert(0, str(_app_dir))

import numpy as np

from app.config.dataset import dataset_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    logger.warning("matplotlib not available — skipping chart generation")


def _load_json(path: Path) -> dict:
    with open(path) as f:
        return dict(json.load(f))


def _save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    logger.info("Saved %s", path)


def _plot_breed_distribution(
    breeds: list[tuple[str, int]],
    output_path: Path,
) -> None:
    if not HAS_MPL:
        return
    names, counts = zip(*breeds) if breeds else ([], [])
    fig, ax = plt.subplots(figsize=(14, 7))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(names)))
    bars = ax.barh(range(len(names)), counts, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Image Count", fontsize=11)
    ax.set_title("Breed Distribution (Oxford-IIIT Pet Dataset)", fontsize=13, fontweight="bold")
    ax.set_xlim(0, max(counts) * 1.15 if counts else 1)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                str(count), va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved breed distribution chart: %s", output_path)


def _plot_species_distribution(
    cat_count: int,
    dog_count: int,
    output_path: Path,
) -> None:
    if not HAS_MPL:
        return
    labels = ["Cats", "Dogs"]
    sizes = [cat_count, dog_count]
    colors_pie = ["#3498db", "#e74c3c"]
    explode = (0.03, 0.03)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    wedges, texts, autotexts = ax1.pie(
        sizes, labels=labels, autopct="%1.1f%%", startangle=90,
        colors=colors_pie, explode=explode, shadow=False,
        textprops={"fontsize": 11},
    )
    for at in autotexts:
        at.set_fontweight("bold")
    ax1.set_title("Species Split", fontsize=12, fontweight="bold")

    bars = ax2.bar(labels, sizes, color=colors_pie, width=0.5, edgecolor="white")
    ax2.set_ylabel("Image Count", fontsize=11)
    ax2.set_title("Species Count", fontsize=12, fontweight="bold")
    for bar, count in zip(bars, sizes):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                 str(count), ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, max(sizes) * 1.15)

    fig.tight_layout()
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved species distribution chart: %s", output_path)


def main() -> None:
    processed_dir = dataset_config.PROCESSED_DIR
    metadata_dir = dataset_config.METADATA_DIR
    metadata_dir.mkdir(parents=True, exist_ok=True)

    # ── Load source data ──────────────────────────────────────────────
    fm_path = processed_dir / "feature_metadata.json"
    fs_path = processed_dir / "feature_statistics.json"

    if not fm_path.is_file():
        logger.error("feature_metadata.json not found at %s — run feature generation first", fm_path)
        sys.exit(1)

    fm = _load_json(fm_path)
    fs = _load_json(fs_path) if fs_path.is_file() else {}

    label_dist: dict[str, int] = fs.get("label_distribution", {})
    sorted_breeds = sorted(label_dist.items(), key=lambda x: x[1], reverse=True)

    counts = [c for _, c in sorted_breeds]
    largest_breed = sorted_breeds[0] if sorted_breeds else ("", 0)
    smallest_breed = sorted_breeds[-1] if sorted_breeds else ("", 0)

    n_samples = fm.get("n_samples", 0)
    elapsed = fm.get("elapsed_seconds", 0)
    avg_time_per_image = round(elapsed / n_samples, 4) if n_samples and elapsed else 0.0

    # ── dataset_statistics.json ───────────────────────────────────────
    dataset_stats: dict = {
        "dataset": fm.get("dataset", "Oxford-IIIT Pet Dataset"),
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "source_metadata": str(fm_path),

        "total_images": n_samples,
        "total_breeds": fm.get("n_breeds", 0),
        "cat_images": fm.get("cat_images", 0),
        "dog_images": fm.get("dog_images", 0),
        "cat_dog_ratio": {
            "cat_pct": round(fm.get("cat_images", 0) / n_samples * 100, 2) if n_samples else 0,
            "dog_pct": round(fm.get("dog_images", 0) / n_samples * 100, 2) if n_samples else 0,
        },

        "breed_distribution": {b: c for b, c in sorted_breeds},
        "largest_breed": {"name": largest_breed[0], "count": largest_breed[1]},
        "smallest_breed": {"name": smallest_breed[0], "count": smallest_breed[1]},

        "images_per_breed_stats": {
            "min": min(counts) if counts else 0,
            "max": max(counts) if counts else 0,
            "mean": round(sum(counts) / len(counts), 1) if counts else 0.0,
            "median": float(np.median(counts)) if counts else 0,
            "std": round(float(np.std(counts)), 1) if counts else 0.0,
        },

        "feature_dimensions": fm.get("n_features", 0),
        "average_feature_length": fm.get("n_features", 0),
        "feature_dtype": fs.get("dtype", "float32"),

        "hog_config": fm.get("hog_config", {}),
        "preprocessing": fm.get("preprocessing", {}),

        "processing": {
            "total_time_seconds": elapsed,
            "average_time_per_image_seconds": avg_time_per_image,
            "n_skipped": fm.get("n_skipped", 0),
            "n_failed": fm.get("n_failed", 0),
        },
    }
    _save_json(dataset_stats, metadata_dir / "dataset_statistics.json")

    # ── feature_statistics.json (enriched copy) ───────────────────────
    feature_stats: dict = {
        "shape": fs.get("shape", [n_samples, fm.get("n_features", 0)]),
        "dtype": fs.get("dtype", "float32"),
        "min": fs.get("min"),
        "max": fs.get("max"),
        "mean": fs.get("mean"),
        "std": fs.get("std"),
        "sparsity": fs.get("sparsity"),
        "total_elements": n_samples * fm.get("n_features", 0),
        "label_distribution": label_dist,
        "per_feature_summary": fs.get("per_feature_summary", {}),
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }
    _save_json(feature_stats, metadata_dir / "feature_statistics.json")

    # ── Charts ────────────────────────────────────────────────────────
    _plot_breed_distribution(sorted_breeds, metadata_dir / "breed_distribution.png")
    _plot_species_distribution(
        fm.get("cat_images", 0),
        fm.get("dog_images", 0),
        metadata_dir / "species_distribution.png",
    )

    # ── Summary ───────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  Dataset Analytics Complete")
    print("=" * 60)
    print(f"  Total images:       {n_samples}")
    print(f"  Total breeds:       {fm.get('n_breeds', 0)} ({fm.get('cat_images', 0)} cats, {fm.get('dog_images', 0)} dogs)")
    print(f"  Feature dim:        {fm.get('n_features', 0)}")
    print(f"  Avg time/image:     {avg_time_per_image:.2f}s")
    print(f"  Largest breed:      {largest_breed[0]} ({largest_breed[1]})")
    print(f"  Smallest breed:     {smallest_breed[0]} ({smallest_breed[1]})")
    print(f"  Output:             {metadata_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
