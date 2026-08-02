from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from app.config.dataset import DatasetConfig, dataset_config

logger = logging.getLogger(__name__)

BREED_INDEX_RE = re.compile(r"^(.+)_(\d+)\.\w+$")


@dataclass
class ValidationIssue:
    category: str
    file: Path | None = None
    message: str = ""


@dataclass
class ValidationReport:
    total_files: int = 0
    valid_count: int = 0
    issues: list[ValidationIssue] = field(default_factory=list)
    breed_counts: dict[str, int] = field(default_factory=dict)
    species_counts: dict[str, int] = field(default_factory=dict)
    empty_folders: list[Path] = field(default_factory=list)

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    @property
    def summary(self) -> str:
        lines = [
            "Dataset Validation Report",
            "=" * 40,
            f"Total files scanned:   {self.total_files}",
            f"Valid images:          {self.valid_count}",
            f"Issues found:          {self.issue_count}",
        ]
        if self.species_counts:
            lines.append("")
            for sp, cnt in sorted(self.species_counts.items()):
                lines.append(f"  {sp}: {cnt}")
        if self.breed_counts:
            lines.append(f"\nBreeds detected: {len(self.breed_counts)}")
        if self.empty_folders:
            lines.append(f"\nEmpty folders: {len(self.empty_folders)}")
        if self.issues:
            lines.append("")
            counts: dict[str, int] = {}
            for issue in self.issues:
                counts[issue.category] = counts.get(issue.category, 0) + 1
            for cat, cnt in sorted(counts.items()):
                lines.append(f"  {cat}: {cnt}")
        return "\n".join(lines)

    def print_report(self) -> None:
        print(self.summary)
        if self.issues:
            print("\nIssue details:")
            for issue in self.issues:
                loc = f" [{issue.file}]" if issue.file else ""
                print(f"  [{issue.category}]{loc} {issue.message}")
        if self.empty_folders:
            print("\nEmpty folders:")
            for fld in sorted(self.empty_folders):
                print(f"  {fld}")


def _is_supported(ext: str, cfg: DatasetConfig) -> bool:
    return ext.lower() in cfg.SUPPORTED_FORMATS


def _parse_breed(filename: str) -> str | None:
    m = BREED_INDEX_RE.match(filename)
    if m:
        return m.group(1)
    return None


def _classify_species(subdir_name: str, breed_counts: dict[str, int]) -> str:
    if subdir_name in ("cats", "cat"):
        return "cat"
    if subdir_name in ("dogs", "dog"):
        return "dog"
    cat_keywords = ["cat", "siamese", "persian", "bengal", "maine", "abyssinian",
                    "ragdoll", "sphynx", "birman", "burmese", "scottish"]
    for name in breed_counts:
        if any(kw in name.lower() for kw in cat_keywords):
            return "cat"
    return "dog"


def validate_dataset(cfg: DatasetConfig | None = None) -> ValidationReport:
    _cfg = cfg or dataset_config
    report = ValidationReport()

    search_dirs = [
        ("cats", _cfg.CATS_DIR),
        ("dogs", _cfg.DOGS_DIR),
    ]

    seen_filenames: dict[str, list[Path]] = {}
    species_image_counts: dict[str, int] = {}

    for species_label, search_dir in search_dirs:
        if not search_dir.is_dir():
            report.empty_folders.append(search_dir)
            continue

        for file_path in sorted(search_dir.rglob("*")):
            if not file_path.is_file():
                continue

            ext = file_path.suffix
            if not _is_supported(ext, _cfg):
                report.issues.append(ValidationIssue(
                    category="unsupported_format",
                    file=file_path,
                    message=f"Extension '{ext}' is not in {_cfg.SUPPORTED_FORMATS}",
                ))
                continue

            report.total_files += 1

            try:
                with Image.open(file_path) as img:
                    img.verify()
                report.valid_count += 1
            except Exception as exc:
                report.issues.append(ValidationIssue(
                    category="corrupted",
                    file=file_path,
                    message=f"Failed to open / verify: {exc}",
                ))
                continue

            filename = file_path.name
            seen_filenames.setdefault(filename, []).append(file_path)

            breed_name = _parse_breed(filename)
            if breed_name is None:
                report.issues.append(ValidationIssue(
                    category="invalid_label",
                    file=file_path,
                    message=f"Filename does not match '{{Breed}}_{{Index}}.{{ext}}' pattern",
                ))
            else:
                report.breed_counts[breed_name] = report.breed_counts.get(breed_name, 0) + 1

            species_image_counts[species_label] = species_image_counts.get(species_label, 0) + 1

    for sp_label, count in species_image_counts.items():
        species_name = sp_label.replace("s", "") if sp_label.endswith("s") else sp_label
        report.species_counts[species_name] = count

    for dir_entry in [_cfg.CATS_DIR, _cfg.DOGS_DIR]:
        if dir_entry.is_dir() and not any(dir_entry.iterdir()):
            report.empty_folders.append(dir_entry)

            species_label = dir_entry.name
            if species_label not in species_image_counts:
                report.species_counts[species_label.replace("s", "")] = 0

    for filename, paths in seen_filenames.items():
        if len(paths) > 1:
            report.issues.append(ValidationIssue(
                category="duplicate",
                message=f"Filename '{filename}' appears {len(paths)} times: {[str(p) for p in paths]}",
            ))

    if not report.breed_counts:
        pass

    return report
