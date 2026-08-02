"""Concurrency stress test for the PetInsight AI API.

Simulates 10 / 50 / 100 / 500 concurrent users against a real uvicorn
server and reports latency percentiles, throughput, server memory and
CPU for the main endpoints.

Usage::

    python scripts/stress_test.py                # spawns its own server
    python scripts/stress_test.py --no-spawn     # target an existing server
    python scripts/stress_test.py --base-url http://localhost:8000
    python scripts/stress_test.py --levels 10,50,100,500 --users 3

Notes
-----
- Rate limiting is disabled on the spawned server (stress traffic would
  trip the per-IP limits and skew results).
- One uvicorn worker is used so memory/CPU numbers map 1:1 to inference.
- A report is written to ``reports/stress_report.json`` and printed as a
  markdown table.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import psutil

BACKEND_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CANDIDATES = sorted(BACKEND_ROOT.glob("datasets/raw/dogs/*/*.jpg"))
CHECKPOINT = BACKEND_ROOT / "ml" / "pytorch" / "checkpoints" / "best_model.pth"


@dataclass
class RunResult:
    level: int
    endpoint: str
    total_requests: int
    ok: int = 0
    errors: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def avg_ms(self) -> float:
        return statistics.fmean(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def p95_ms(self) -> float:
        return self._percentile(0.95)

    @property
    def p99_ms(self) -> float:
        return self._percentile(0.99)

    def _percentile(self, q: float) -> float:
        if not self.latencies_ms:
            return 0.0
        ordered = sorted(self.latencies_ms)
        idx = min(len(ordered) - 1, int(q * len(ordered)))
        return ordered[idx]


async def _run_level(
    client: httpx.AsyncClient,
    endpoint: str,
    level: int,
    requests_per_user: int,
    payload_factory,
) -> tuple[RunResult, float]:
    result = RunResult(level=level, endpoint=endpoint, total_requests=level * requests_per_user)

    async def worker(_: int) -> None:
        for _ in range(requests_per_user):
            start = time.perf_counter()
            try:
                response = await payload_factory(client)
                elapsed = (time.perf_counter() - start) * 1000
                if response.status_code == 200:
                    result.ok += 1
                else:
                    result.errors += 1
                result.latencies_ms.append(elapsed)
            except httpx.HTTPError:
                result.errors += 1

    started = time.perf_counter()
    await asyncio.gather(*(worker(i) for i in range(level)))
    return result, time.perf_counter() - started


def _health_factory(base: str):
    async def make(client: httpx.AsyncClient):
        return await client.get(f"{base}/api/v1/health")
    return make


def _predict_factory(base: str, image: bytes):
    async def make(client: httpx.AsyncClient):
        return await client.post(
            f"{base}/api/v1/predict",
            files={"file": ("dog.jpg", image, "image/jpeg")},
        )
    return make


def _explain_factory(base: str, image: bytes):
    async def make(client: httpx.AsyncClient):
        return await client.post(
            f"{base}/api/v1/predict/explain",
            files={"file": ("dog.jpg", image, "image/jpeg")},
        )
    return make


def _batch_factory(base: str, image: bytes, count: int):
    files = [("files", (f"dog_{i}.jpg", image, "image/jpeg")) for i in range(count)]

    async def make(client: httpx.AsyncClient):
        return await client.post(f"{base}/api/v1/predict/batch", files=files)
    return make


def _breeds_factory(base: str):
    async def make(client: httpx.AsyncClient):
        return await client.get(f"{base}/breeds")
    return make


def _breed_detail_factory(base: str, name: str = "Labrador Retriever"):
    async def make(client: httpx.AsyncClient):
        return await client.get(f"{base}/breed/{name}")
    return make


def _search_factory(base: str, query: str = "retriever"):
    async def make(client: httpx.AsyncClient):
        return await client.post(f"{base}/breeds/search", json={"query": query})
    return make


def _comparison_factory(base: str):
    async def make(client: httpx.AsyncClient):
        return await client.post(
            f"{base}/comparison",
            json={"breeds": ["Labrador Retriever", "Golden Retriever", "German Shepherd"]},
        )
    return make


def _analytics_factory(base: str, path: str):
    async def make(client: httpx.AsyncClient):
        # Without MongoDB these return 503 — still reported so the chart
        # shows DB dependency latency behaviour.
        return await client.get(f"{base}{path}")
    return make


def _model_info_factory(base: str):
    async def make(client: httpx.AsyncClient):
        return await client.get(f"{base}/api/v1/metadata/model-info")
    return make


async def _wait_ready(base: str, timeout: float = 180.0) -> None:
    deadline = time.monotonic() + timeout
    async with httpx.AsyncClient(timeout=5.0) as client:
        while time.monotonic() < deadline:
            try:
                resp = await client.get(f"{base}/api/v1/ready")
                if resp.status_code == 200:
                    body = resp.json()
                    if body.get("model_loaded") or body.get("status") == "ready":
                        return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2)
        raise RuntimeError(f"Server did not become ready within {timeout}s")


def _spawn_server(port: int, workers: int = 1) -> subprocess.Popen:
    env = dict(os.environ)
    env.update(
        {
            "RATE_LIMIT_ENABLED": "false",
            "LOG_LEVEL": "WARNING",
            "STRUCTURED_LOG": "false",
            "ENVIRONMENT": "production",
            "JWT_SECRET_KEY": "stress-test-only-secret",
            "ADMIN_USERNAME": "stress",
            "ADMIN_PASSWORD": "stress-test-only",
            "MODEL_PATH": str(CHECKPOINT),
        }
    )
    python = sys.executable
    cmd = [python, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
           "--port", str(port), "--log-level", "warning"]
    if workers > 1:
        cmd.append("--workers")
        cmd.append(str(workers))
    proc = subprocess.Popen(
        cmd,
        cwd=str(BACKEND_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc


def _server_pid(proc: subprocess.Popen) -> int:
    """`python -m uvicorn` spawns a child worker; sample that process."""
    try:
        children = proc.children()
    except AttributeError:
        children = []
    if children:
        return children[0].pid
    return proc.pid


def _live_worker_pid(proc: subprocess.Popen | None, fallback_pid: int) -> int:
    """Track the process actually serving traffic (uvicorn spawns a child
    worker under `python -m`; with --workers it spawns several)."""
    if proc is not None:
        try:
            parent = psutil.Process(proc.pid)
            children = parent.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.Error):
            children = []
        candidates = [proc.pid] + [c.pid for c in children]
    elif fallback_pid:
        candidates = [fallback_pid]
    else:
        return 0
    best, best_rss = 0, 0
    for pid in candidates:
        try:
            rss = psutil.Process(pid).memory_info().rss
        except psutil.NoSuchProcess:
            continue
        if rss > best_rss:
            best, best_rss = pid, rss
    return best


def _sample_server_stats(proc: subprocess.Popen | None, duration: float, fallback_pid: int = 0) -> dict:
    pid = _live_worker_pid(proc, fallback_pid)
    if not pid:
        return {
            "rss_start_mb": 0.0, "rss_peak_mb": 0.0, "rss_end_mb": 0.0,
            "cpu_avg_pct": 0.0,
        }
    ps_proc = psutil.Process(pid)
    rss_samples: list[int] = []
    cpu_samples: list[float] = []
    ps_proc.cpu_percent(interval=None)  # prime
    end = time.monotonic() + duration
    while time.monotonic() < end:
        try:
            rss_samples.append(ps_proc.memory_info().rss)
            cpu_samples.append(ps_proc.cpu_percent(interval=None))
        except psutil.NoSuchProcess:
            break
        time.sleep(0.25)
    if not rss_samples:
        return {
            "rss_start_mb": 0.0, "rss_peak_mb": 0.0, "rss_end_mb": 0.0,
            "cpu_avg_pct": 0.0,
        }
    return {
        "rss_start_mb": round(rss_samples[0] / 1e6, 1),
        "rss_peak_mb": round(max(rss_samples) / 1e6, 1),
        "rss_end_mb": round(rss_samples[-1] / 1e6, 1),
        "cpu_avg_pct": round(statistics.fmean(cpu_samples), 1) if cpu_samples else 0.0,
    }


def _row(result: RunResult, stats: dict, wall_seconds: float) -> dict:
    return {
        "concurrency": result.level,
        "endpoint": result.endpoint,
        "requests": result.total_requests,
        "ok": result.ok,
        "errors": result.errors,
        "avg_ms": round(result.avg_ms, 1),
        "p95_ms": round(result.p95_ms, 1),
        "p99_ms": round(result.p99_ms, 1),
        "req_per_s": round(result.total_requests / max(wall_seconds, 0.001), 1),
        "wall_s": round(wall_seconds, 1),
        "rss_start_mb": stats["rss_start_mb"],
        "rss_peak_mb": stats["rss_peak_mb"],
        "rss_end_mb": stats["rss_end_mb"],
        "cpu_avg_pct": stats["cpu_avg_pct"],
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-spawn", action="store_true", help="target an existing server")
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--levels", default="10,50,100,500", help="comma-separated concurrency levels")
    parser.add_argument("--users", type=int, default=3, help="sequential requests per user")
    parser.add_argument("--workers", type=int, default=1, help="uvicorn workers for the spawned server")
    parser.add_argument("--no-batch", action="store_true", help="skip batch endpoint runs")
    args = parser.parse_args()

    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    if not SAMPLE_CANDIDATES:
        raise SystemExit("No sample dog images found under datasets/raw/dogs")
    if not CHECKPOINT.is_file():
        raise SystemExit(f"Trained model not found: {CHECKPOINT}")
    image = SAMPLE_CANDIDATES[0].read_bytes()
    print(f"Stress test â€” server {args.base_url}, image {SAMPLE_CANDIDATES[0].name} "
          f"({len(image) / 1024:.0f} KB), levels {levels}")

    proc: subprocess.Popen | None = None
    server_pid = 0
    try:
        if args.no_spawn:
            port = int(args.base_url.rsplit(":", 1)[-1])
            server_pid = int(os.environ.get("STRESS_SERVER_PID", "0"))
        else:
            port = int(args.base_url.rsplit(":", 1)[-1])
            proc = _spawn_server(port, workers=args.workers)
            server_pid = _server_pid(proc)
            await _wait_ready(args.base_url)

        rows: list[dict] = []
        async with httpx.AsyncClient(timeout=120.0) as client:
            # Warm-up (model + JIT paths)
            for _ in range(3):
                r = await _predict_factory(args.base_url, image)(client)
                if r.status_code != 200:
                    raise SystemExit(f"Warm-up predict failed: {r.status_code} {r.text[:300]}")

            for level in levels:
                for endpoint, factory in [
                    ("/api/v1/health", _health_factory(args.base_url)),
                    ("/breeds", _breeds_factory(args.base_url)),
                    ("/api/v1/predict", _predict_factory(args.base_url, image)),
                ]:
                    result, wall = await _run_level(client, endpoint, level, args.users, factory)
                    stats = _sample_server_stats(proc, 2.0, fallback_pid=server_pid)
                    rows.append(_row(result, stats, wall))
                    print(f"  [{level:>3} users] {endpoint}: avg={result.avg_ms:.0f}ms "
                          f"p95={result.p95_ms:.0f}ms p99={result.p99_ms:.0f}ms "
                          f"ok={result.ok} err={result.errors}")

                if not args.no_batch:
                    for count in (5, 25):
                        result, wall = await _run_level(
                            client, f"/api/v1/predict/batch x{count}",
                            level, 1, _batch_factory(args.base_url, image, count),
                        )
                        stats = _sample_server_stats(proc, 2.0, fallback_pid=server_pid)
                        rows.append(_row(result, stats, wall))
                        print(f"  [{level:>3} users] batch x{count}: avg={result.avg_ms:.0f}ms "
                              f"p95={result.p95_ms:.0f}ms p99={result.p99_ms:.0f}ms "
                              f"ok={result.ok} err={result.errors}")

                if level == levels[0]:  # grad-cam is heavy; single concurrency point
                    result, wall = await _run_level(
                        client, "/api/v1/predict/explain", level, 1,
                        _explain_factory(args.base_url, image),
                    )
                    stats = _sample_server_stats(proc, 2.0, fallback_pid=server_pid)
                    rows.append(_row(result, stats, wall))
                    print(f"  [{level:>3} users] grad-cam: avg={result.avg_ms:.0f}ms "
                          f"p95={result.p95_ms:.0f}ms p99={result.p99_ms:.0f}ms "
                          f"ok={result.ok} err={result.errors}")

            # Extended read endpoints (benchmarked at every level; the
            # DB-backed analytics routes report 503 when MongoDB is absent)
            for endpoint, factory in [
                ("/breed/{name}", _breed_detail_factory(args.base_url)),
                ("/breeds/search", _search_factory(args.base_url)),
                ("/comparison", _comparison_factory(args.base_url)),
                ("/api/v1/metadata", _model_info_factory(args.base_url)),
                ("/analytics/overview", _analytics_factory(args.base_url, "/analytics/overview")),
                ("/analytics/popular-breeds", _analytics_factory(args.base_url, "/analytics/popular-breeds")),
            ]:
                result, wall = await _run_level(client, endpoint, level, args.users, factory)
                stats = _sample_server_stats(proc, 2.0, fallback_pid=server_pid)
                rows.append(_row(result, stats, wall))
                print(f"  [{level:>3} users] {endpoint}: avg={result.avg_ms:.0f}ms "
                      f"p95={result.p95_ms:.0f}ms p99={result.p99_ms:.0f}ms "
                      f"ok={result.ok} err={result.errors}")

        report = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "image": SAMPLE_CANDIDATES[0].name,
            "checkpoint": str(CHECKPOINT),
            "levels": levels,
            "requests_per_user": args.users,
            "rows": rows,
        }
        reports_dir = BACKEND_ROOT / "reports"
        reports_dir.mkdir(exist_ok=True)
        out = reports_dir / "stress_report.json"
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print("\n== Stress report ==")
        header = ("concurrency | endpoint | requests | ok | avg_ms | p95 | p99 | req/s | wall_s "
                  "| rss_start_mb | rss_peak_mb | rss_end_mb | cpu_avg%")
        print(header)
        print("-" * len(header))
        for r in rows:
            print(f"{r['concurrency']:>10} | {r['endpoint']:<22} | {r['requests']:>6} | {r['ok']:>3} "
                  f"| {r['avg_ms']:>6} | {r['p95_ms']:>4} | {r['p99_ms']:>4} | {r['req_per_s']:>6} "
                  f"| {r['wall_s']:>6} | {r['rss_start_mb']:>11} | {r['rss_peak_mb']:>12} "
                  f"| {r['rss_end_mb']:>11} | {r['cpu_avg_pct']:>7}")
        print(f"\nReport written to {out}")
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    asyncio.run(main())

