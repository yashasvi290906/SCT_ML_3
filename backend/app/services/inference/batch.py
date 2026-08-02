"""Batch prediction: folders (recursive), image lists, parallel loading,
memory-safe chunked inference, CSV/JSON export, progress bars.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from PIL import Image
from tqdm import tqdm

from app.services.inference.exceptions import (
    InvalidImage,
)
from app.services.inference.predictor import InferencePredictor
from app.services.inference.schemas import BatchResult
from app.services.inference.utils import (
    SUPPORTED_EXTENSIONS,
    elapsed_ms,
    new_request_id,
)

logger = logging.getLogger(__name__)

_DEFAULT_CHUNK_SIZE = 8


def _decode_one(path: Path) -> dict[str, Any]:
    """Fully preprocess one image file (runs inside a worker thread)."""
    try:
        from app.services.inference.preprocessing import PreprocessingPipeline

        pipeline = PreprocessingPipeline()
        image = pipeline.from_path(path)
        return {"path": path, "image": image, "error": None}
    except Exception as exc:  # noqa: BLE001 - report per-file failures
        return {"path": path, "image": None, "error": f"{type(exc).__name__}: {exc}"}


class BatchPredictor:
    """Predict many images with decoding parallelism + batched forwards."""

    def __init__(
        self,
        predictor: InferencePredictor,
        max_workers: int = 4,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
    ) -> None:
        self.predictor = predictor
        self.max_workers = max(1, int(max_workers))
        self.chunk_size = max(1, int(chunk_size))

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------

    def predict_folder(
        self,
        folder: str | Path,
        recursive: bool = True,
        extensions: Iterable[str] = SUPPORTED_EXTENSIONS,
        limit: int | None = None,
        progress: bool = True,
        top_k: int | None = None,
        include_breed_info: bool | None = None,
    ) -> BatchResult:
        """Predict every image under ``folder`` (optionally recursive)."""
        folder = Path(folder)
        if not folder.is_dir():
            raise InvalidImage(f"Folder not found: {folder}")
        pattern = "**/*" if recursive else "*"
        exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
        paths = [
            p for p in sorted(folder.glob(pattern))
            if p.is_file() and p.suffix.lower() in exts
        ]
        if limit is not None:
            paths = paths[:limit]
        if not paths:
            logger.warning("No images found under %s", folder)
            return BatchResult(results=[], errors=[], n_images=0, n_ok=0,
                               n_failed=0, total_latency_ms=0.0, mean_latency_ms=0.0)
        logger.info("Batch: %d images from %s (recursive=%s)", len(paths), folder, recursive)
        return self._run(paths, progress=progress, top_k=top_k,
                         include_breed_info=include_breed_info)

    def predict_paths(
        self,
        paths: Iterable[str | Path],
        progress: bool = True,
        top_k: int | None = None,
        include_breed_info: bool | None = None,
    ) -> BatchResult:
        paths = [Path(p) for p in paths]
        return self._run(paths, progress=progress, top_k=top_k,
                         include_breed_info=include_breed_info)

    def predict_images(
        self,
        images: list[np.ndarray | Image.Image],
        color_order: str = "rgb",
        progress: bool = True,
        top_k: int | None = None,
        include_breed_info: bool | None = None,
    ) -> BatchResult:
        """Predict an in-memory list of images with chunked batched forwards."""
        start = time.perf_counter()
        results: list[Any] = []
        for chunk_start in range(0, len(images), self.chunk_size):
            chunk = images[chunk_start:chunk_start + self.chunk_size]
            results.extend(self.predictor.predict_batch(
                chunk, color_order=color_order, top_k=top_k,
                include_breed_info=include_breed_info,
            ))
        total = elapsed_ms(start)
        return BatchResult(
            results=results, errors=[], n_images=len(images),
            n_ok=len(results), n_failed=0,
            total_latency_ms=round(total, 2),
            mean_latency_ms=round(total / max(1, len(results)), 2),
            device=self.predictor.device, backend=self.predictor.backend,
            request_id=new_request_id("batch"),
        )

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_csv(self, batch: BatchResult, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "prediction", "confidence", "top3",
                             "latency_ms", "device", "backend", "request_id", "timestamp"])
            for r in batch.results:
                writer.writerow([
                    r.image_path or "", r.prediction, f"{r.confidence:.4f}",
                    "|".join(f"{t.breed}:{t.confidence:.3f}" for t in r.top3),
                    f"{r.latency_ms:.2f}", r.device, r.backend,
                    r.request_id, r.timestamp.isoformat(),
                ])
        logger.info("Exported CSV: %s", path)
        return path

    def export_json(self, batch: BatchResult, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(batch.model_dump(mode="json"), f, indent=2)
        logger.info("Exported JSON: %s", path)
        return path

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _run(
        self,
        paths: list[Path],
        progress: bool,
        top_k: int | None,
        include_breed_info: bool | None,
    ) -> BatchResult:
        start = time.perf_counter()
        decoded = self._decode_parallel(paths, progress=progress)

        results: list[Any] = []
        errors: list[dict] = []
        for chunk in self._chunks(decoded, self.chunk_size):
            ok = [entry for entry in chunk if entry["image"] is not None]
            for entry in (e for e in chunk if e["image"] is None):
                errors.append({"path": str(entry["path"]), "error": entry["error"]})
            if ok:
                chunk_results = self.predictor.infer_preprocessed(
                    [entry["image"] for entry in ok],
                    top_k=top_k,
                    include_breed_info=include_breed_info,
                )
                for path, result in zip((entry["path"] for entry in ok), chunk_results):
                    result.request_id = new_request_id()
                    result.image_path = str(path)
                    results.append(result)

        total = elapsed_ms(start)
        batch = BatchResult(
            results=results, errors=errors,
            n_images=len(paths), n_ok=len(results), n_failed=len(errors),
            total_latency_ms=round(total, 2),
            mean_latency_ms=round(total / max(1, len(results)), 2),
            device=self.predictor.device, backend=self.predictor.backend,
            request_id=new_request_id("batch"),
        )
        logger.info(
            "Batch complete: %d ok, %d failed, total %.1fs, mean %.1fms/image",
            batch.n_ok, batch.n_failed, total / 1000.0, batch.mean_latency_ms,
        )
        return batch

    def _decode_parallel(
        self,
        paths: list[Path],
        progress: bool,
    ) -> list[dict[str, Any]]:
        iterator: Iterable[Path] = paths
        if progress:
            iterator = tqdm(paths, desc="Loading images", unit="img", leave=False)
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(_decode_one, iterator))

    @staticmethod
    def _chunks(items: list, size: int) -> Iterable[list]:
        for i in range(0, len(items), size):
            yield items[i:i + size]
