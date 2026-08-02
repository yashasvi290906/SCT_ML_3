from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetConfig:
    # ── Dataset source metadata ────────────────────────────────────────
    SOURCE_NAME: str = "Oxford-IIIT Pet Dataset"
    SOURCE_URL: str = "https://www.robots.ox.ac.uk/~vgg/data/pets/"
    NUM_BREEDS: int = 37
    NUM_IMAGES: int = 7_349

    # ── Directory layout (relative to project root) ────────────────────
    BASE_DIR: Path = Path("datasets")
    RAW_DIR: Path = BASE_DIR / "raw"
    CATS_DIR: Path = RAW_DIR / "cats"
    DOGS_DIR: Path = RAW_DIR / "dogs"
    PROCESSED_DIR: Path = BASE_DIR / "processed"
    METADATA_DIR: Path = BASE_DIR / "metadata"

    # ── Train / validation / test split ────────────────────────────────
    TRAIN_SPLIT: float = 0.70
    VAL_SPLIT: float = 0.15
    TEST_SPLIT: float = 0.15

    # ── Image loading ──────────────────────────────────────────────────
    IMAGE_SIZE: tuple[int, int] = (128, 128)
    SUPPORTED_FORMATS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
    MAX_FILE_SIZE_MB: int = 10

    # ── Reproducibility ────────────────────────────────────────────────
    RANDOM_SEED: int = 42


dataset_config = DatasetConfig()
