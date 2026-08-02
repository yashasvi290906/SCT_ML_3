"""Single-request latency probe.

Spawns a fresh uvicorn server and measures predict latency under three
conditions: 1 request, 10 sequential, 10 concurrent. Isolates whether
slowdowns come from base latency or concurrency effects.

Usage::

    python scripts/latency_probe.py
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.stress_test import (  # noqa: E402
    BACKEND_ROOT,
    SAMPLE_CANDIDATES,
    _predict_factory,
    _spawn_server,
    _wait_ready,
)


async def main() -> None:
    port = 8777
    base = f"http://127.0.0.1:{port}"
    image = SAMPLE_CANDIDATES[0].read_bytes()
    print(f"image: {SAMPLE_CANDIDATES[0].name} ({len(image) // 1024} KB)")

    proc = _spawn_server(port)
    try:
        await _wait_ready(base)
        async with httpx.AsyncClient(timeout=120.0) as client:
            make = _predict_factory(base, image)

            async def one() -> float:
                start = time.perf_counter()
                resp = await make(client)
                return (time.perf_counter() - start) * 1000, resp.status_code

            # single
            lat, code = await one()
            print(f"single request: {lat:.0f} ms (status {code})")

            # sequential
            seq: list[float] = []
            for _ in range(10):
                lat, code = await one()
                seq.append(lat)
            print(f"10 sequential: avg={statistics.fmean(seq):.0f} ms "
                  f"p95={sorted(seq)[8]:.0f} ms (status {code})")

            # concurrent
            con: list[tuple[float, int]] = await asyncio.gather(*(one() for _ in range(10)))
            lats = [l for l, _ in con]
            codes = {c for _, c in con}
            print(f"10 concurrent: avg={statistics.fmean(lats):.0f} ms "
                  f"p95={sorted(lats)[8]:.0f} ms max={max(lats):.0f} ms (statuses {codes})")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    asyncio.run(main())
