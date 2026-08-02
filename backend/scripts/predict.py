"""CLI for single-image and batch inference.

Examples::

    py scripts/predict.py tests/fixtures/boxer_59.jpg
    py scripts/predict.py --topk 3 --json images/pet.jpg
    py scripts/predict.py --folder images/ --recursive --csv results.csv --json results.json
    py scripts/predict.py --benchmark images/ --iterations 10 --benchmark-json benchmark.json
    py scripts/predict.py images/pet.jpg --device cpu --backend pytorch
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_app_dir = Path(__file__).resolve().parent.parent
if str(_app_dir) not in sys.path:
    sys.path.insert(0, str(_app_dir))

from app.services.inference import (
    BatchPredictor,
    InferenceConfig,
    InferencePredictor,
    ModelLoader,
    benchmark,
    save_benchmark,
)
from app.services.inference.exceptions import (
    InferenceError,
    InvalidImage,
    ModelNotLoaded,
    UnsupportedFormat,
)

BACKEND_CHOICES = ("pytorch", "torchscript", "onnx")


def _resolve_checkpoint(args: argparse.Namespace) -> Path:
    checkpoint = Path(args.checkpoint)
    if args.backend == "pytorch" and not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    return checkpoint


def _build_predictor(args: argparse.Namespace) -> InferencePredictor:
    config = InferenceConfig(
        checkpoint_path=args.checkpoint,
        backend=args.backend,
        device=args.device,
        onnx_path=args.onnx,
        torchscript_path=args.torchscript,
    )
    loader = ModelLoader.get_instance(config)
    return InferencePredictor(loader=loader)


def _print_single(result) -> None:
    top = " | ".join(f"{t.breed} ({t.confidence * 100:.1f}%)" for t in result.top3)
    print(f"prediction: {result.prediction} ({result.confidence * 100:.2f}%)")
    print(f"top3:       {top}")
    print(f"latency:    {result.latency_ms:.2f} ms total "
          f"(preprocess {result.preprocess_ms:.2f} / inference {result.inference_ms:.2f} / "
          f"postprocess {result.postprocess_ms:.2f})")
    print(f"model:      {result.model} v{result.version} "
          f"[{result.backend} @ {result.device}]  request_id={result.request_id}")
    flags = []
    if result.unknown:
        flags.append("unknown")
    if result.low_confidence:
        flags.append("low-confidence")
    if flags:
        print(f"flags:      {', '.join(flags)}")


def _save_single(result, args: argparse.Namespace) -> None:
    if args.json:
        out = Path(args.json)
        out.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        print(f"json:       {out}")
    if args.save:
        out_dir = Path(args.save)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{Path(args.image).stem}_result.json"
        out.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        print(f"saved:      {out}")


def _run_single(args: argparse.Namespace) -> int:
    predictor = _build_predictor(args)
    try:
        result = predictor.predict_from_path(args.image, top_k=args.topk)
    except (InvalidImage, UnsupportedFormat) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ModelNotLoaded as exc:
        print(f"model not loaded: {exc}", file=sys.stderr)
        return 3
    except InferenceError as exc:
        print(f"inference error: {exc}", file=sys.stderr)
        return 4
    _print_single(result)
    _save_single(result, args)
    return 0


def _run_folder(args: argparse.Namespace) -> int:
    predictor = _build_predictor(args)
    batcher = BatchPredictor(predictor)
    start = time.perf_counter()
    try:
        batch = batcher.predict_folder(
            args.folder,
            recursive=args.recursive,
            limit=args.limit,
            top_k=args.topk,
        )
    except InferenceError as exc:
        print(f"batch error: {exc}", file=sys.stderr)
        return 4
    elapsed = (time.perf_counter() - start) * 1000

    print(f"images:     {batch.n_ok} succeeded, {batch.n_failed} failed "
          f"({batch.n_images} total)")
    print(f"latency:    {elapsed:.0f} ms wall for the folder "
          f"({batch.total_latency_ms:.2f} ms model time, "
          f"{batch.mean_latency_ms:.2f} ms/image mean)")
    for r in batch.results[: args.top_n]:
        print(f"  {r.image_path}: {r.prediction} ({r.confidence * 100:.1f}%)")
    for err in batch.errors[: args.top_n]:
        print(f"  FAIL {err['path']}: {err['error']}", file=sys.stderr)

    if args.csv:
        batcher.export_csv(batch, args.csv)
        print(f"csv:        {args.csv}")
    if args.json:
        batcher.export_json(batch, args.json)
        print(f"json:       {args.json}")
    return 0


def _run_benchmark(args: argparse.Namespace) -> int:
    import numpy as np
    import cv2

    predictor = _build_predictor(args)
    folder = Path(args.folder)
    if not folder.is_dir():
        print(f"folder not found: {folder}", file=sys.stderr)
        return 2
    paths = sorted(
        p for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        print("no images found in folder", file=sys.stderr)
        return 2

    images = []
    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        images.append(img)
    if not images:
        print("could not decode any images", file=sys.stderr)
        return 2

    result = benchmark(predictor, images, iterations=args.iterations, warmup=args.warmup)
    out = args.benchmark_json
    save_benchmark(result, out)
    print(json.dumps(result.to_dict(), indent=2))
    print(f"benchmark:  {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pet breed classifier — inference CLI (single, batch, benchmark)",
    )
    parser.add_argument("image", nargs="?", help="image file to classify")
    parser.add_argument("--folder", help="batch mode: classify every image in a folder")
    parser.add_argument("--recursive", action="store_true", help="recurse into subfolders")
    parser.add_argument("--limit", type=int, default=None, help="max images to process")
    parser.add_argument("--topk", type=int, default=3, help="number of top predictions")
    parser.add_argument("--top-n", dest="top_n", type=int, default=5,
                        help="rows to print in batch mode")
    parser.add_argument("--backend", choices=BACKEND_CHOICES, default="pytorch")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda[:N]")
    parser.add_argument("--checkpoint", default="ml/pytorch/checkpoints/best_model.pth")
    parser.add_argument("--onnx", help="ONNX model path (backend=onnx)")
    parser.add_argument("--torchscript", help="TorchScript model path (backend=torchscript)")
    parser.add_argument("--json", help="write single/batch results as JSON")
    parser.add_argument("--csv", help="write batch results as CSV")
    parser.add_argument("--save", help="directory for single-image result files")
    parser.add_argument("--benchmark", action="store_true",
                        help="benchmark mode (requires --folder)")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--benchmark-json", default="reports/benchmark.json")
    args = parser.parse_args()

    if args.benchmark:
        if not args.folder:
            parser.error("--benchmark requires --folder")
        return _run_benchmark(args)
    if args.folder:
        return _run_folder(args)
    if not args.image:
        parser.error("provide an image path or --folder")
    return _run_single(args)


if __name__ == "__main__":
    sys.exit(main())
