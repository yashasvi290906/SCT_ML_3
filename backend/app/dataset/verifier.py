from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Supported image extensions ──────────────────────────────────────────
SUPPORTED_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png"}


# ── Data structures ────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    dataset: str = "Oxford-IIIT Pet Dataset"
    validated_at: str = ""
    total_annotations: int = 0
    total_breeds: int = 0
    cat_breeds: int = 0
    dog_breeds: int = 0
    total_images: int = 0
    cat_images: int = 0
    dog_images: int = 0
    images_per_breed: dict[str, int] = field(default_factory=dict)
    min_images_per_breed: int = 0
    max_images_per_breed: int = 0
    avg_images_per_breed: float = 0.0
    train_count: int = 0
    test_count: int = 0
    missing_images: list[str] = field(default_factory=list)
    extra_images: list[str] = field(default_factory=list)
    corrupted_images: list[str] = field(default_factory=list)
    empty_folders: list[str] = field(default_factory=list)
    extra_folders: list[str] = field(default_factory=list)
    missing_folders: list[str] = field(default_factory=list)
    incorrect_breed_placement: list[str] = field(default_factory=list)
    incorrect_species_placement: list[str] = field(default_factory=list)
    unsupported_files: list[str] = field(default_factory=list)
    duplicate_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    breed_list: list[str] = field(default_factory=list)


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


# ── Breed name helpers (mirrors organizer.py) ──────────────────────────

_MISSING_SPECIES_NAMES: dict[int, str] = {1: "cat", 2: "dog"}


def _to_breed_name(prefix: str, species_id: int) -> str:
    name = prefix.replace("_", " ").strip()
    if species_id == 1:
        return f"{name} Cat"
    return name.title()


# ── Annotation parser ──────────────────────────────────────────────────

@dataclass
class _Annotation:
    image_id: str
    breed_name: str
    species: str
    class_id: int
    breed_id: int
    split: str | None


def _parse_annotations(list_path: Path) -> list[_Annotation]:
    result: list[_Annotation] = []
    text = list_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        image_id = parts[0]
        class_id = int(parts[1])
        species_id = int(parts[2])
        breed_id = int(parts[3])
        underscore_idx = image_id.rfind("_")
        breed_prefix = image_id[:underscore_idx] if underscore_idx != -1 else image_id
        species = _MISSING_SPECIES_NAMES.get(species_id, "unknown")
        breed_name = _to_breed_name(breed_prefix, species_id)
        result.append(
            _Annotation(
                image_id=image_id,
                breed_name=breed_name,
                species=species,
                class_id=class_id,
                breed_id=breed_id,
                split=None,
            )
        )
    return result


def _parse_split_file(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    ids: set[str] = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts:
            ids.add(parts[0])
    return ids


def _assign_splits(annotations: list[_Annotation], trainval_path: Path, test_path: Path) -> None:
    trainval_ids = _parse_split_file(trainval_path)
    test_ids = _parse_split_file(test_path)
    for ann in annotations:
        if ann.image_id in test_ids:
            ann.split = "test"
        elif ann.image_id in trainval_ids:
            ann.split = "train"


# ── Verifier ───────────────────────────────────────────────────────────

class DatasetVerifier:
    """Verify the integrity of an organised Oxford-IIIT Pet Dataset.

    Scans the breed folder structure created by ``DatasetOrganizer`` and
    cross-references every image against the original annotations.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        list_path: str | Path,
        trainval_path: str | Path | None = None,
        test_path: str | Path | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir).resolve()
        self.list_path = Path(list_path).resolve()

        annotations_dir = self.list_path.parent
        self.trainval_path = Path(trainval_path).resolve() if trainval_path else (annotations_dir / "trainval.txt").resolve()
        self.test_path = Path(test_path).resolve() if test_path else (annotations_dir / "test.txt").resolve()

    # ── Public API ─────────────────────────────────────────────────────

    def run(self) -> ValidationResult:
        """Run the full validation.  Returns a ``ValidationResult``."""
        if not self.dataset_dir.is_dir():
            raise NotADirectoryError(f"Dataset directory not found: {self.dataset_dir}")
        if not self.list_path.is_file():
            raise FileNotFoundError(f"Annotation file not found: {self.list_path}")

        annotations = _parse_annotations(self.list_path)
        _assign_splits(annotations, self.trainval_path, self.test_path)
        expected = self._build_expected_index(annotations)
        actual = self._scan_actual(expected)
        result = ValidationResult(validated_at=datetime.utcnow().isoformat() + "Z")
        self._cross_reference(expected, actual, result, annotations)
        self._compute_stats(result)
        self._write_report(result)
        logger.info("Validation complete — %d images, %d breeds", result.total_images, result.total_breeds)
        return result

    # ── Index builders ─────────────────────────────────────────────────

    def _build_expected_index(self, annotations: list[_Annotation]) -> dict[str, dict[str, str]]:
        """Build ``{image_id: {"breed": ..., "species": ..., "split": ...}}`` from annotations."""
        index: dict[str, dict[str, str]] = {}
        for ann in annotations:
            filename = f"{ann.image_id}.jpg"
            index[filename] = {
                "breed": ann.breed_name,
                "species": ann.species,
                "split": ann.split or "unknown",
            }
        return index

    def _scan_actual(self, expected: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
        """Scan the organised directory tree and build a similar index.

        Returns ``{filename: {"breed": ..., "species": ..., "rel_path": ...}}``.
        """
        index: dict[str, dict[str, str]] = {}
        for species_dir in ("cats", "dogs"):
            species_path = self.dataset_dir / species_dir
            if not species_path.is_dir():
                continue
            for breed_dir in sorted(species_path.iterdir()):
                if not breed_dir.is_dir():
                    continue
                for img_path in breed_dir.iterdir():
                    if not img_path.is_file():
                        continue
                    index[img_path.name] = {
                        "breed": breed_dir.name,
                        "species": species_dir.rstrip("s"),
                        "rel_path": f"{species_dir}/{breed_dir.name}/{img_path.name}",
                    }
        return index

    # ── Cross-reference ───────────────────────────────────────────────

    def _cross_reference(
        self,
        expected: dict[str, dict[str, str]],
        actual: dict[str, dict[str, str]],
        result: ValidationResult,
        annotations: list[_Annotation],
    ) -> None:
        result.total_annotations = len(annotations)

        expected_filenames: set[str] = set(expected)
        actual_filenames: set[str] = set(actual)

        # ── Missing images (annotated but not found on disk) ──────────
        missing = expected_filenames - actual_filenames
        result.missing_images = sorted(missing)

        # ── Extra images (on disk but not in annotations) ─────────────
        extra = actual_filenames - expected_filenames
        result.extra_images = sorted(extra)

        # ── Check every expected file that IS on disk ─────────────────
        breed_counts: dict[str, int] = {}
        cat_count = 0
        dog_count = 0

        for img_name in expected_filenames & actual_filenames:
            exp = expected[img_name]
            act = actual[img_name]

            result.total_images += 1

            # Track per-breed counts
            breed_counts[exp["breed"]] = breed_counts.get(exp["breed"], 0) + 1
            if exp["species"] == "cat":
                cat_count += 1
            else:
                dog_count += 1

            # Track split counts
            if exp["split"] == "train":
                result.train_count += 1
            elif exp["split"] == "test":
                result.test_count += 1

            # Incorrect breed placement (image belongs in a different breed folder)
            if act["breed"] != exp["breed"]:
                result.incorrect_breed_placement.append(
                    f"{img_name}: expected breed '{exp['breed']}', found in '{act['breed']}'"
                )

            # Incorrect species placement (image in wrong species tree)
            if act["species"] != exp["species"]:
                result.incorrect_species_placement.append(
                    f"{img_name}: expected species '{exp['species']}', found in '{act['species']}'"
                )

            # Validate image integrity
            img_path = self.dataset_dir / act["rel_path"]
            if not _is_valid_image(img_path):
                result.corrupted_images.append(act["rel_path"])

        result.cat_images = cat_count
        result.dog_images = dog_count
        result.images_per_breed = dict(sorted(breed_counts.items()))

        # ── Check extra files for corruption / bad extensions ─────────
        for img_name in extra:
            act = actual[img_name]
            img_path = self.dataset_dir / act["rel_path"]
            ext = Path(img_name).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                result.unsupported_files.append(act["rel_path"])
            elif not _is_valid_image(img_path):
                result.corrupted_images.append(act["rel_path"])

        # ── Detect duplicate filenames (same name in multiple folders) ─
        seen: dict[str, list[str]] = {}
        for img_name, act in actual.items():
            seen.setdefault(img_name, []).append(act["rel_path"])
        for img_name, paths in seen.items():
            if len(paths) > 1:
                result.duplicate_files.append(f"{img_name} appears in: {', '.join(paths)}")

        # ── Detect empty / extra / missing folders ────────────────────
        expected_breeds_by_species: dict[str, set[str]] = {"cat": set(), "dog": set()}
        for ann in annotations:
            expected_breeds_by_species[ann.species].add(ann.breed_name)

        for species_dir_name, species_key in [("cats", "cat"), ("dogs", "dog")]:
            species_path = self.dataset_dir / species_dir_name
            expected_breeds = expected_breeds_by_species[species_key]
            actual_breed_dirs: set[str] = set()

            if species_path.is_dir():
                for breed_dir in species_path.iterdir():
                    if not breed_dir.is_dir():
                        continue
                    actual_breed_dirs.add(breed_dir.name)
                    # Empty folder check
                    if not any(breed_dir.iterdir()):
                        result.empty_folders.append(str(breed_dir.relative_to(self.dataset_dir)))
            else:
                result.warnings.append(f"Species directory missing: {species_dir_name}/")
                continue

            # Missing breed folders
            missing_folders = expected_breeds - actual_breed_dirs
            for f in sorted(missing_folders):
                result.missing_folders.append(f"{species_dir_name}/{f}")

            # Extra breed folders
            extra_folders = actual_breed_dirs - expected_breeds
            for f in sorted(extra_folders):
                result.extra_folders.append(f"{species_dir_name}/{f}")

        # ── Breed list ────────────────────────────────────────────────
        result.breed_list = sorted(breed_counts.keys())
        cat_breeds = {b for b in result.breed_list if b.lower().endswith(" cat")}
        result.cat_breeds = len(cat_breeds)
        result.dog_breeds = len(result.breed_list) - result.cat_breeds
        result.total_breeds = len(result.breed_list)

        # ── Warnings ──────────────────────────────────────────────────
        if result.missing_images:
            result.warnings.append(f"Missing images (annotated but not found): {len(result.missing_images)}")
        if result.extra_images:
            result.warnings.append(f"Extra images (on disk but not in annotations): {len(result.extra_images)}")
        if result.corrupted_images:
            result.warnings.append(f"Corrupted images: {len(result.corrupted_images)}")
        if result.unsupported_files:
            result.warnings.append(f"Unsupported image formats: {len(result.unsupported_files)}")
        if result.duplicate_files:
            result.warnings.append(f"Duplicate filenames across folders: {len(result.duplicate_files)}")
        if result.incorrect_breed_placement:
            result.warnings.append(f"Incorrect breed placement: {len(result.incorrect_breed_placement)}")
        if result.incorrect_species_placement:
            result.warnings.append(f"Incorrect species placement: {len(result.incorrect_species_placement)}")
        if result.empty_folders:
            result.warnings.append(f"Empty breed folders: {len(result.empty_folders)}")
        if result.missing_folders:
            result.warnings.append(f"Missing breed folders: {len(result.missing_folders)}")
        if result.extra_folders:
            result.warnings.append(f"Extra breed folders (not in annotations): {len(result.extra_folders)}")

    def _compute_stats(self, result: ValidationResult) -> None:
        counts = [v for v in result.images_per_breed.values()]
        result.min_images_per_breed = min(counts) if counts else 0
        result.max_images_per_breed = max(counts) if counts else 0
        result.avg_images_per_breed = round(sum(counts) / len(counts), 1) if counts else 0.0

    # ── Report writer ─────────────────────────────────────────────────

    def _write_report(self, result: ValidationResult) -> None:
        lines: list[str] = [
            "# Dataset Validation Report",
            "",
            f"**Dataset:** {result.dataset}",
            f"**Validated at:** {result.validated_at}",
            "",
            "---",
            "",
            "## Dataset Summary",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Total Annotations | {result.total_annotations} |",
            f"| Total Breeds | {result.total_breeds} |",
            f"| Cat Breeds | {result.cat_breeds} |",
            f"| Dog Breeds | {result.dog_breeds} |",
            f"| Total Images | {result.total_images} |",
            f"| Cat Images | {result.cat_images} |",
            f"| Dog Images | {result.dog_images} |",
            f"| Min Images/Breed | {result.min_images_per_breed} |",
            f"| Max Images/Breed | {result.max_images_per_breed} |",
            f"| Avg Images/Breed | {result.avg_images_per_breed} |",
            f"| Train Split | {result.train_count} |",
            f"| Test Split | {result.test_count} |",
            "",
            "## Images Per Breed",
            "",
            "| Breed | Images |",
            "|---|---|",
        ]
        for breed, count in sorted(result.images_per_breed.items()):
            lines.append(f"| {breed} | {count} |")

        if result.missing_images:
            lines.extend(["", "## Missing Images", ""])
            for fname in result.missing_images[:20]:
                lines.append(f"- {fname}")
            if len(result.missing_images) > 20:
                lines.append(f"- *... and {len(result.missing_images) - 20} more*")

        if result.extra_images:
            lines.extend(["", "## Extra Images (Not in Annotations)", ""])
            for fname in result.extra_images[:20]:
                lines.append(f"- {fname}")
            if len(result.extra_images) > 20:
                lines.append(f"- *... and {len(result.extra_images) - 20} more*")

        if result.corrupted_images:
            lines.extend(["", "## Corrupted Images", ""])
            for fname in result.corrupted_images[:20]:
                lines.append(f"- {fname}")
            if len(result.corrupted_images) > 20:
                lines.append(f"- *... and {len(result.corrupted_images) - 20} more*")

        if result.unsupported_files:
            lines.extend(["", "## Unsupported Image Formats", ""])
            for fname in result.unsupported_files[:20]:
                lines.append(f"- {fname}")
            if len(result.unsupported_files) > 20:
                lines.append(f"- *... and {len(result.unsupported_files) - 20} more*")

        if result.duplicate_files:
            lines.extend(["", "## Duplicate Filenames", ""])
            for dup in result.duplicate_files[:20]:
                lines.append(f"- {dup}")
            if len(result.duplicate_files) > 20:
                lines.append(f"- *... and {len(result.duplicate_files) - 20} more*")

        if result.empty_folders:
            lines.extend(["", "## Empty Folders", ""])
            for f in result.empty_folders:
                lines.append(f"- {f}")

        if result.missing_folders:
            lines.extend(["", "## Missing Breed Folders", ""])
            for f in result.missing_folders:
                lines.append(f"- {f}")

        if result.extra_folders:
            lines.extend(["", "## Extra Breed Folders (Not in Annotations)", ""])
            for f in result.extra_folders:
                lines.append(f"- {f}")

        if result.incorrect_breed_placement:
            lines.extend(["", "## Incorrect Breed Placement", ""])
            for err in result.incorrect_breed_placement[:20]:
                lines.append(f"- {err}")
            if len(result.incorrect_breed_placement) > 20:
                lines.append(f"- *... and {len(result.incorrect_breed_placement) - 20} more*")

        if result.incorrect_species_placement:
            lines.extend(["", "## Incorrect Species Placement", ""])
            for err in result.incorrect_species_placement[:20]:
                lines.append(f"- {err}")
            if len(result.incorrect_species_placement) > 20:
                lines.append(f"- *... and {len(result.incorrect_species_placement) - 20} more*")

        if result.warnings:
            lines.extend(["", "## Warnings", ""])
            for w in result.warnings:
                lines.append(f"- {w}")

        if not any([result.missing_images, result.extra_images, result.corrupted_images,
                     result.unsupported_files, result.duplicate_files, result.empty_folders,
                     result.missing_folders, result.extra_folders, result.incorrect_breed_placement,
                     result.incorrect_species_placement]):
            lines.extend(["", "## Validation Result", "", "**PASSED** — No issues detected. Dataset is ready for feature extraction."])

        report_path = self.dataset_dir / "dataset_validation_report.md"
        report_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Validation report written to %s", report_path)
