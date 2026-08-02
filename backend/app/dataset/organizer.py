from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

# ── Supported image extensions ──────────────────────────────────────────
SUPPORTED_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png"}
ANNOTATION_HEADER_LINES = 6


# ── Data structures ────────────────────────────────────────────────────

@dataclass
class ImageAnnotation:
    image_id: str
    breed_prefix: str
    breed_name: str
    class_id: int
    species: str
    breed_id: int
    split: str | None

    @property
    def source_filename(self) -> str:
        return f"{self.image_id}.jpg"

    @property
    def target_dir(self) -> str:
        return f"{self.species}s/{self.breed_name}"

    @property
    def target_path(self) -> str:
        return f"{self.target_dir}/{self.source_filename}"


@dataclass
class DatasetOrganizeResult:
    total_annotations: int = 0
    total_breeds: int = 0
    cat_breeds: int = 0
    dog_breeds: int = 0
    organized: int = 0
    skipped: int = 0
    missing: int = 0
    corrupted: int = 0
    unsupported: int = 0
    duplicates: list[str] = field(default_factory=list)
    missing_images: list[str] = field(default_factory=list)
    corrupted_images: list[str] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)
    unsupported_files: list[str] = field(default_factory=list)
    train_count: int = 0
    test_count: int = 0
    images_per_breed: dict[str, int] = field(default_factory=dict)
    breed_list: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ── Breed name helpers ─────────────────────────────────────────────────

def _to_breed_name(prefix: str, species_id: int) -> str:
    """Convert an Oxford filename prefix to a human-readable breed name.

    Cat filenames start with an uppercase letter and their breed names
    get a `` Cat`` suffix.  Dog filenames start lowercase and are simply
    title-cased.
    """
    name = prefix.replace("_", " ").strip()
    if species_id == 1:
        return f"{name} Cat"
    return name.title()


def _validate_image(path: Path) -> bool:
    """Quick integrity check — file non-empty with valid JPEG/PNG header."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    header = path.read_bytes()[:8]
    if header[:2] == b"\xff\xd8":
        return True
    if header[:8] == b"\x89PNG\r\n\x1a\n":
        return True
    return False


# ── Annotation parser ──────────────────────────────────────────────────

_MISSING_SPECIES_NAMES: dict[int, str] = {1: "cat", 2: "dog"}


def _parse_split_file(path: Path) -> set[str]:
    """Read trainval.txt or test.txt and return the set of image IDs."""
    if not path.is_file():
        return set()
    ids: set[str] = set()
    text = path.read_text()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts:
            ids.add(parts[0])
    return ids


def _parse_annotations(list_path: Path) -> list[ImageAnnotation]:
    """Parse list.txt and return all annotations."""
    annotations: list[ImageAnnotation] = []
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
        if underscore_idx == -1:
            breed_prefix = image_id
        else:
            breed_prefix = image_id[:underscore_idx]

        species = _MISSING_SPECIES_NAMES.get(species_id, "unknown")
        breed_name = _to_breed_name(breed_prefix, species_id)

        annotations.append(
            ImageAnnotation(
                image_id=image_id,
                breed_prefix=breed_prefix,
                breed_name=breed_name,
                class_id=class_id,
                species=species,
                breed_id=breed_id,
                split=None,
            )
        )
    return annotations


def _assign_splits(annotations: list[ImageAnnotation], trainval_path: Path, test_path: Path) -> None:
    """Assign train/test splits from trainval.txt and test.txt."""
    trainval_ids = _parse_split_file(trainval_path)
    test_ids = _parse_split_file(test_path)
    for ann in annotations:
        if ann.image_id in test_ids:
            ann.split = "test"
        elif ann.image_id in trainval_ids:
            ann.split = "train"
        else:
            ann.split = None


# ── Main organizer ─────────────────────────────────────────────────────

class DatasetOrganizer:
    """Organise the Oxford-IIIT Pet Dataset into a breed-based folder structure.

    Usage::

        org = DatasetOrganizer(
            list_path="datasets/raw/annotations/list.txt",
            image_dir="datasets/raw/catvdog-images",
            output_dir="datasets/raw",
        )
        result = org.run()

    Parameters
    ----------
    list_path : str | Path
        Path to the ``list.txt`` annotation file.
    trainval_path : str | Path | None
        Path to ``trainval.txt`` (split info).  If omitted, inferred from
        ``list_path``'s parent directory.
    test_path : str | Path | None
        Path to ``test.txt`` (split info).  Inferred if omitted.
    image_dir : str | Path
        Directory containing the raw images (``.jpg``, ``.png``).
    output_dir : str | Path
        Root output directory where ``cats/`` and ``dogs/`` will be created.
    """

    def __init__(
        self,
        list_path: str | Path,
        image_dir: str | Path,
        output_dir: str | Path,
        trainval_path: str | Path | None = None,
        test_path: str | Path | None = None,
    ) -> None:
        self.list_path = Path(list_path)
        self.image_dir = Path(image_dir)
        self.output_dir = Path(output_dir)

        annotations_dir = self.list_path.parent
        self.trainval_path = Path(trainval_path) if trainval_path else annotations_dir / "trainval.txt"
        self.test_path = Path(test_path) if test_path else annotations_dir / "test.txt"

        self._images_per_breed: dict[str, int] = {}
        self._breed_list: list[str] = []

    # ── Public API ─────────────────────────────────────────────────────

    def run(self) -> DatasetOrganizeResult:
        """Execute the full organisation pipeline.

        Returns a ``DatasetOrganizeResult`` with all statistics.
        """
        annotations = self._load_annotations()
        result = self._validate_annotations(annotations)
        self._copy_images(annotations, result)
        self._write_metadata(result)
        self._write_report(result)
        return result

    # ── Internal steps ─────────────────────────────────────────────────

    def _load_annotations(self) -> list[ImageAnnotation]:
        """Parse list.txt and assign train/test splits."""
        for p in (self.list_path, self.image_dir):
            if not p.exists():
                raise FileNotFoundError(f"Required path does not exist: {p}")

        annotations = _parse_annotations(self.list_path)
        _assign_splits(annotations, self.trainval_path, self.test_path)
        return annotations

    def _validate_annotations(self, annotations: list[ImageAnnotation]) -> DatasetOrganizeResult:
        """Check for duplicates, missing images, unsupported formats."""
        result = DatasetOrganizeResult()

        seen: dict[str, list[str]] = {}
        breed_set: dict[str, int] = {}
        cat_breeds_set: set[str] = set()
        dog_breeds_set: set[str] = set()
        result.total_annotations = len(annotations)

        for ann in annotations:
            # Track per-breed counts
            if ann.species == "cat":
                cat_breeds_set.add(ann.breed_name)
            else:
                dog_breeds_set.add(ann.breed_name)
            breed_set[ann.breed_name] = breed_set.get(ann.breed_name, 0) + 1

            # Duplicate detection
            if ann.image_id in seen:
                result.duplicates.append(ann.image_id)
            seen.setdefault(ann.image_id, []).append(ann.breed_name)

            # Split counts
            if ann.split == "train":
                result.train_count += 1
            elif ann.split == "test":
                result.test_count += 1

            # Check source image exists
            src = self.image_dir / ann.source_filename
            if not src.is_file():
                result.missing_images.append(ann.source_filename)
                result.missing += 1
                continue

            # Check extension
            if src.suffix.lower() not in SUPPORTED_EXTENSIONS:
                result.unsupported_files.append(ann.source_filename)
                result.unsupported += 1
                continue

            # Validate image integrity
            if not _validate_image(src):
                result.corrupted_images.append(ann.source_filename)
                result.corrupted += 1

        result.images_per_breed = dict(sorted(breed_set.items()))
        result.breed_list = sorted(breed_set.keys())
        result.total_breeds = len(breed_set)
        result.cat_breeds = len(cat_breeds_set)
        result.dog_breeds = len(dog_breeds_set)

        # Warnings
        if result.duplicates:
            result.warnings.append(f"Duplicate image IDs found: {len(result.duplicates)}")
        if result.missing:
            result.warnings.append(f"Missing images: {result.missing}")
        if result.corrupted:
            result.warnings.append(f"Corrupted images: {result.corrupted}")
        if result.unsupported:
            result.warnings.append(f"Unsupported formats: {result.unsupported}")

        return result

    def _copy_images(self, annotations: list[ImageAnnotation], result: DatasetOrganizeResult) -> None:
        """Copy every valid image into ``<output_dir>/<species>/<breed>/``.

        Skips images that are missing, corrupted, or in an unsupported format.
        Never overwrites an existing target file.
        """
        invalid = set(result.missing_images)
        invalid.update(result.corrupted_images)
        invalid.update(result.unsupported_files)

        breed_counts: dict[str, int] = {}
        existing_count = 0

        for ann in annotations:
            if ann.source_filename in invalid:
                result.skipped_files.append(ann.source_filename)
                result.skipped += 1
                continue

            src = self.image_dir / ann.source_filename
            dst = self.output_dir / ann.target_path

            if dst.exists():
                result.skipped_files.append(ann.source_filename)
                result.skipped += 1
                existing_count += 1
                continue

            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            result.organized += 1
            breed_counts[ann.breed_name] = breed_counts.get(ann.breed_name, 0) + 1

        if existing_count:
            result.warnings.append(f"Already existed (not overwritten): {existing_count}")

    def _write_metadata(self, result: DatasetOrganizeResult) -> None:
        """Write ``metadata.json`` to the output directory."""
        meta = {
            "dataset": "Oxford-IIIT Pet Dataset",
            "source_url": "https://www.robots.ox.ac.uk/~vgg/data/pets/",
            "organized_at": datetime.utcnow().isoformat() + "Z",
            "total_annotations": result.total_annotations,
            "total_organized": result.organized,
            "total_skipped": result.skipped,
            "total_breeds": result.total_breeds,
            "cat_breeds": result.cat_breeds,
            "dog_breeds": result.dog_breeds,
            "train_split": result.train_count,
            "test_split": result.test_count,
            "missing_images": result.missing,
            "corrupted_images": result.corrupted,
            "skipped_files": result.skipped,
            "breeds": result.breed_list,
            "images_per_breed": result.images_per_breed,
            "warnings": result.warnings,
        }
        meta_path = self.output_dir / "metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.info("Metadata written to %s", meta_path)

    def _write_report(self, result: DatasetOrganizeResult) -> None:
        """Write ``organization_report.md`` to the output directory."""
        lines: list[str] = [
            "# Dataset Organization Report",
            "",
            f"**Dataset:** Oxford-IIIT Pet Dataset",
            f"**Organized at:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}",
            "",
            "---",
            "",
            "## Dataset Summary",
            "",
            f"| Metric | Value |",
            f"|---|---|",
            f"| Total Annotations | {result.total_annotations} |",
            f"| Total Breeds | {result.total_breeds} |",
            f"| Cat Breeds | {result.cat_breeds} |",
            f"| Dog Breeds | {result.dog_breeds} |",
            f"| Successfully Organized | {result.organized} |",
            f"| Skipped | {result.skipped} |",
            f"| Missing Images | {result.missing} |",
            f"| Corrupted Images | {result.corrupted} |",
            f"| Unsupported Formats | {result.unsupported} |",
            "",
            "## Split Counts",
            "",
            f"| Split | Count |",
            f"|---|---|",
            f"| Train | {result.train_count} |",
            f"| Test | {result.test_count} |",
        ]
        if remaining := result.total_annotations - result.train_count - result.test_count:
            lines.extend([f"| Unassigned | {remaining} |"])

        lines.extend([
            "",
            "## Images Per Breed",
            "",
            "| Breed | Images |",
            "|---|---|",
        ])
        for breed, count in sorted(result.images_per_breed.items()):
            lines.append(f"| {breed} | {count} |")

        if result.warnings:
            lines.extend(["", "## Warnings", ""])
            for w in result.warnings:
                lines.append(f"- {w}")

        if result.skipped_files:
            lines.extend(["", "## Skipped Files", ""])
            for fname in result.skipped_files:
                lines.append(f"- {fname}")

        report_path = self.output_dir / "organization_report.md"
        report_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Report written to %s", report_path)
