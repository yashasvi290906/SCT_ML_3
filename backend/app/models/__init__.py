"""Domain models for the PetInsight AI backend.

These are plain (pydantic-free) domain objects shared across service
layers; API-facing shapes live in :mod:`app.schemas`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModelInfo:
    """High-level descriptor of the trained model."""

    name: str
    version: str
    backend: str
    device: str
    checkpoint_path: Path
    num_breeds: int = 0
    class_names: tuple[str, ...] = field(default_factory=tuple)
    loaded: bool = False
