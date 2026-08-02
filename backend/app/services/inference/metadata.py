"""Breed metadata provider.

Reads ``knowledge/breeds.json`` once (cached) and maps its fields onto the
:class:`BreedInfo` schema.  Fields that are absent from the knowledge base
(notably ``hypoallergenic``) are returned as ``None`` rather than being
fabricated; the short description falls back to the factual
``interesting_facts`` entry when no dedicated description exists.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from app.services.inference.cache import InferenceCache
from app.services.inference.schemas import BreedInfo

logger = logging.getLogger(__name__)

_DEFAULT_KNOWLEDGE_PATH = Path("knowledge/breeds.json")


class BreedMetadataProvider:
    def __init__(
        self,
        data_path: str | Path | None = None,
        cache: InferenceCache | None = None,
    ) -> None:
        self._data_path = Path(data_path or _DEFAULT_KNOWLEDGE_PATH)
        self._cache = cache or InferenceCache()
        self._by_name: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self._data_path.is_file():
            logger.warning("Breed knowledge file not found: %s", self._data_path)
            return {}
        try:
            with open(self._data_path, encoding="utf-8") as f:
                raw = json.load(f)
            return {str(entry["name"]): entry for entry in raw if isinstance(entry, dict)}
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            logger.error("Failed to parse breed knowledge '%s': %s", self._data_path, exc)
            return {}

    def get_breed(self, name: str) -> BreedInfo | None:
        """Return BreedInfo for a breed name (cached), or None if unknown."""
        def _build() -> BreedInfo | None:
            entry = self._by_name.get(name)
            if entry is None:
                return None
            return BreedInfo(
                name=str(entry.get("name", name)),
                species=entry.get("species"),
                origin=entry.get("origin"),
                lifespan=entry.get("lifespan"),
                weight=entry.get("weight"),
                temperament=entry.get("temperament"),
                exercise_needs=entry.get("exercise_needs"),
                hypoallergenic=entry.get("hypoallergenic"),
                description=entry.get("description") or entry.get("interesting_facts"),
                energy_level=entry.get("energy_level"),
                coat_type=entry.get("coat_type"),
            )

        return self._cache.get_or_set(f"breed_info:{name}", _build)

    def all_breeds(self) -> list[str]:
        return list(self._by_name)

    def breed_count(self) -> int:
        return len(self._by_name)
