"""Breed knowledge service — stores and queries structured breed information.

Separate from the ML pipeline.  Breed data is loaded from a JSON file on
startup; swap the data source to MongoDB by implementing ``_load_data``
differently.

Usage:
    service = BreedKnowledgeService()
    service.get_breed("Golden Retriever")
    service.search_breed("hypoallergenic", species="cat")
    service.compare_breeds(["Persian Cat", "Siamese Cat"])
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

from app.schemas.breed import BreedDetail, BreedSummary


class BreedKnowledgeService:
    """Provides read-only access to structured breed knowledge.

    Data is loaded once from ``knowledge/breeds.json``.  To switch to
    MongoDB or another backend, override ``_load_data``.
    Results of ``get_breed`` are cached per argument via ``lru_cache``.
    """

    def __init__(self, data_path: str | Path | None = None):
        self._data_path = Path(data_path or self._default_path())
        self._breeds: list[dict[str, Any]] = []
        self._load_data()

    # ── data loading (swap this for MongoDB) ─────────────────────────

    @staticmethod
    def _default_path() -> Path:
        return Path(__file__).resolve().parent.parent.parent / "knowledge" / "breeds.json"

    def _load_data(self) -> None:
        import json
        if not self._data_path.is_file():
            self._breeds = []
            return
        with open(self._data_path) as f:
            self._breeds = json.load(f)
        # Reset caches when data is reloaded
        self.get_breed.cache_clear()
        self.list_breeds.cache_clear()

    def reload(self) -> None:
        """Reload breed data from disk (useful after updating the JSON)."""
        self._load_data()

    # ── public API ───────────────────────────────────────────────────

    @property
    def breed_count(self) -> int:
        return len(self._breeds)

    @functools.lru_cache(maxsize=1)
    def list_breeds(self) -> list[BreedSummary]:
        """Return a lightweight summary of every breed."""
        return [
            BreedSummary(name=b["name"], species=b["species"], origin=b["origin"])
            for b in self._breeds
        ]

    @functools.lru_cache(maxsize=128)
    def get_breed(self, name: str) -> BreedDetail | None:
        """Return full details for a single breed by exact name (case-insensitive)."""
        match = _find_exact(self._breeds, name)
        return BreedDetail(**match) if match else None

    def search_breed(
        self,
        query: str = "",
        species: str | None = None,
        energy_level: str | None = None,
        trainability: str | None = None,
        apartment_friendly: bool | None = None,
        good_with_children: bool | None = None,
        good_with_other_pets: bool | None = None,
        limit: int = 20,
    ) -> list[BreedDetail]:
        """Search breeds by keyword and optional filters.

        Parameters
        ----------
        query : str
            Free-text keyword matched against name, temperament, and origin.
        species, energy_level, trainability : str, optional
            Exact-match filters.
        apartment_friendly, good_with_children, good_with_other_pets : bool, optional
            Boolean filters.
        limit : int
            Maximum results (default 20, max 100).

        Returns
        -------
        list[BreedDetail]
            Matching breeds sorted alphabetically by name.
        """
        results: list[dict[str, Any]] = []
        q = query.strip().lower()

        for b in self._breeds:
            if not self._match_filters(b, species, energy_level, trainability,
                                       apartment_friendly, good_with_children,
                                       good_with_other_pets):
                continue
            if q and not self._keyword_match(b, q):
                continue
            results.append(b)
            if len(results) >= limit:
                break

        results.sort(key=lambda x: x["name"].lower())
        return [BreedDetail(**b) for b in results]

    def compare_breeds(self, names: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
        """Compare two or more breeds side-by-side.

        Returns
        -------
        (breed_data, shared_traits)
            *breed_data* is a list of ``{"breed": name, "details": BreedDetail}`` dicts.
            *shared_traits* lists fields that have identical values across all breeds.
        """
        if not names:
            return [], []

        matched: list[dict[str, Any]] = []
        for name in names:
            m = _find_exact(self._breeds, name)
            if m:
                matched.append(m)

        comparison_field_keys = [
            "origin", "country", "lifespan", "energy_level", "trainability",
            "grooming_needs", "apartment_friendly", "good_with_children",
            "good_with_other_pets", "climate_suitability",
        ]

        shared: list[str] = []
        if len(matched) > 1:
            for key in comparison_field_keys:
                values = {str(m.get(key)) for m in matched}
                if len(values) == 1:
                    shared.append(key)

        result_data = [
            {"breed": m["name"], "details": BreedDetail(**m)}
            for m in matched
        ]
        return result_data, shared

    # ── internal helpers ─────────────────────────────────────────────

    @staticmethod
    def _match_filters(
        b: dict[str, Any],
        species: str | None,
        energy_level: str | None,
        trainability: str | None,
        apartment_friendly: bool | None,
        good_with_children: bool | None,
        good_with_other_pets: bool | None,
    ) -> bool:
        if species and b.get("species") != species:
            return False
        if energy_level and b.get("energy_level") != energy_level:
            return False
        if trainability and b.get("trainability") != trainability:
            return False
        if apartment_friendly is not None and b.get("apartment_friendly") != apartment_friendly:
            return False
        if good_with_children is not None and b.get("good_with_children") != good_with_children:
            return False
        if good_with_other_pets is not None and b.get("good_with_other_pets") != good_with_other_pets:
            return False
        return True

    @staticmethod
    def _keyword_match(b: dict[str, Any], query: str) -> bool:
        fields = [str(v) for v in [
            b.get("name"), b.get("temperament"), b.get("origin"),
            b.get("interesting_facts"), b.get("diet"),
        ]]
        return any(query in f.lower() for f in fields)


def _find_exact(breeds: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    name_lower = name.lower().strip()
    # exact match first
    for b in breeds:
        if b["name"].lower() == name_lower:
            return b
    # prefix match: "Persian" matches "Persian Cat"
    for b in breeds:
        bname = b["name"].lower()
        if bname.startswith(name_lower) or name_lower.startswith(bname):
            return b
    # word-level match
    name_words = set(name_lower.split())
    for b in breeds:
        bname_words = set(b["name"].lower().split())
        if name_words & bname_words:
            return b
    return None
