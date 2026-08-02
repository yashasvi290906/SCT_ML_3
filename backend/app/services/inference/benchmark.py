"""Latency and memory benchmarking for the inference stack.

Produces a JSON-serializable :class:`BenchmarkResult` with per-stage
(preprocess / inference / postprocess / total) latency statistics and
memory usage, written to ``benchmark.json``.
"""

from __future__ import annotations

import json
import logging
import statistics
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.services.inference.predictor import InferencePredictor
from app.services.inference.utils import elapsed_ms, memory_stats

logger = logging.getLogger(__name__)

_P95_IDX = 0.95


@dataclass
class BenchmarkResult:
    """Latency + memory summary for one benchmark run."""

    backend: str
    device: str
    model: str
    version: str
    iterations: int
    warmup: int
    image_count: int
    timings: dict[str, dict[str, float]] = field(default_factory=dict)
    memory: dict[str, float | None] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile(values: list[float], p: float) -> float:
    values = sorted(values)
    if not values:
        return 0.0
    idx = min(len(values) - 1, int(p * len(values)))
    return float(values[idx])


def _summarize(samples: list[float]) -> dict[str, float]:
    return {
        "mean_ms": round(statistics.mean(samples), 2) if samples else 0.0,
        "median_ms": round(statistics.median(samples), 2) if samples else 0.0,
        "p95_ms": round(_percentile(samples, _P95_IDX), 2),
        "min_ms": round(min(samples), 2) if samples else 0.0,
        "max_ms": round(max(samples), 2) if samples else 0.0,
    }


def benchmark(
    predictor: InferencePredictor,
    images: list[np.ndarray | Any],
    iterations: int = 5,
    warmup: int = 1,
) -> BenchmarkResult:
    """Run ``iterations`` passes over ``images`` and summarize latencies."""
    if not images:
        raise ValueError("benchmark requires at least one image")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    tracemalloc.start()
    predictor.ensure_loaded()

    pre_samples: list[float] = []
    infer_samples: list[float] = []
    post_samples: list[float] = []
    total_samples: list[float] = []

    for _ in range(warmup):
        predictor.predict_from_numpy(images[0])

    for _ in range(iterations):
        for image in images:
            t_total = time.perf_counter()
            t0 = time.perf_counter()
            preprocessed = predictor.preprocessing.from_numpy(image)
            pre_samples.append(elapsed_ms(t0))

            t0 = time.perf_counter()
            import torch

            tensor = torch.from_numpy(preprocessed.batched()).float().to(predictor.loader.device_str)
            logits = predictor.loader.predict_logits(tensor)
            infer_samples.append(elapsed_ms(t0))

            t0 = time.perf_counter()
            calibrated = predictor.calibrator.calibrate(logits[0])
            topk = __import__(
                "app.services.inference.postprocessing", fromlist=["top_k_predictions"]
            ).top_k_predictions(calibrated.probs, predictor.class_names, 3)
            post_samples.append(elapsed_ms(t0))
            total_samples.append(elapsed_ms(t_total))
            assert topk  # keep postprocessing alive

    mem = memory_stats(predictor.device)
    tracemalloc.stop()

    result = BenchmarkResult(
        backend=predictor.backend,
        device=predictor.device,
        model=predictor.model_name,
        version=predictor.version,
        iterations=iterations,
        warmup=warmup,
        image_count=len(images),
        timings={
            "preprocess": _summarize(pre_samples),
            "inference": _summarize(infer_samples),
            "postprocess": _summarize(post_samples),
            "total": _summarize(total_samples),
        },
        memory=mem,
    )
    logger.info(
        "Benchmark: backend=%s device=%s total mean=%.1fms p95=%.1fms rss=%.0fMB",
        result.backend, result.device,
        result.timings["total"]["mean_ms"], result.timings["total"]["p95_ms"],
        result.memory.get("rss_mb") or 0.0,
    )
    return result


def save_benchmark(result: BenchmarkResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2)
    logger.info("Benchmark saved: %s", path)
    return path
