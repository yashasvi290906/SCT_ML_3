"""Duplicate breed detection service.

Compares a proposed new breed against the existing breed catalogue and
returns similarity candidates.  Uses:

- **Breed name**: exact match, substring containment, Jaccard word overlap,
  and ``difflib.SequenceMatcher`` ratio.
- **Species**: exact match (cat / dog).
- **Image similarity**: placeholder (always returns ``0.0``).

Weights: name (0.6), species (0.3), image (0.1).

Usage::

    from app.services.duplicate_check import DuplicateCheckService

    checker = DuplicateCheckService()
    candidates = checker.check("Siberian Cat", "cat")
    for c in candidates:
        print(c["breed_name"], c["score"])
"""

from __future__ import annotations

import difflib
import logging
from typing import Any

from app.services.breed_knowledge import BreedKnowledgeService

logger = logging.getLogger(__name__)

WEIGHT_NAME = 0.6
WEIGHT_SPECIES = 0.3
WEIGHT_IMAGE = 0.1


class DuplicateCheckService:
    """Scores a proposed new breed against every known breed."""

    def __init__(self) -> None:
        self._knowledge = BreedKnowledgeService()

    # ── public API ───────────────────────────────────────────────────

    def check(
        self,
        proposed_name: str,
        proposed_species: str,
        threshold: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Return candidates whose total similarity exceeds *threshold*.

        Each candidate dict::

            {
                "breed_name": str,
                "species": str,
                "name_score": float,
                "species_score": float,
                "image_score": float,
                "total_score": float,
            }

        Sorted descending by ``total_score``.
        """
        if not proposed_name.strip():
            return []

        candidates: list[dict[str, Any]] = []
        for breed in self._knowledge._breeds:
            total, name_score, species_score, image_score = self._score_pair(
                proposed_name, proposed_species, breed,
            )
            if total >= threshold:
                candidates.append({
                    "breed_name": breed["name"],
                    "species": breed.get("species", ""),
                    "name_score": round(name_score, 4),
                    "species_score": round(species_score, 4),
                    "image_score": round(image_score, 4),
                    "total_score": round(total, 4),
                })

        candidates.sort(key=lambda c: c["total_score"], reverse=True)
        return candidates

    # ── scoring internals ────────────────────────────────────────────

    def _score_pair(
        self,
        proposed_name: str,
        proposed_species: str,
        existing_breed: dict[str, Any],
    ) -> tuple[float, float, float, float]:
        """Compute (total, name_score, species_score, image_score)."""
        name_score = self._name_similarity(proposed_name, existing_breed["name"])
        species_score = self._species_match(proposed_species, existing_breed.get("species", ""))
        image_score = 0.0  # placeholder

        total = (
            name_score * WEIGHT_NAME
            + species_score * WEIGHT_SPECIES
            + image_score * WEIGHT_IMAGE
        )
        return total, name_score, species_score, image_score

    @staticmethod
    def _name_similarity(a: str, b: str) -> float:
        """Return a score in [0, 1] measuring how similar two breed names are."""
        a = a.strip().lower()
        b = b.strip().lower()
        if not a or not b:
            return 0.0

        # exact match
        if a == b:
            return 1.0

        # one is contained in the other
        if a in b or b in a:
            return 0.8

        # word-level Jaccard
        words_a = set(a.split())
        words_b = set(b.split())
        if words_a and words_b:
            jaccard = len(words_a & words_b) / len(words_a | words_b)
            if jaccard > 0.0:
                return max(jaccard, 0.4)

        # difflib ratio
        ratio = difflib.SequenceMatcher(None, a, b).ratio()
        return max(ratio, 0.0)

    @staticmethod
    def _species_match(proposed: str, existing: str) -> float:
        return 1.0 if proposed.strip().lower() == existing.strip().lower() else 0.0
