"""Fire-and-forget analytics recorder for PetInsight AI.

Collects prediction, contribution, and search events in an in-memory
buffer and flushes them to MongoDB in batches.  The flush runs
asynchronously via ``asyncio.create_task`` so the calling endpoint is
never blocked.

Usage in an endpoint::

    from app.services.analytics import analytics

    analytics.record_prediction(...)
    analytics.record_contribution(...)
    analytics.record_breed_search(...)
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from app.database import get_database
from app.database.collections import ANALYTICS_EVENTS

logger = logging.getLogger(__name__)


class AnalyticsRecorder:
    """Buffered analytics recorder with periodic flush.

    Events are appended to ``_buffer`` and flushed to MongoDB when the
    buffer reaches ``batch_size`` or when ``flush()`` is called explicitly.
    Each flush runs in a separate ``asyncio.create_task`` so callers are
    never blocked.

    The recorder is safe to call from synchronous endpoints — if no
    running event loop is found, the event is still buffered and flushed
    on the next opportunity.

    Parameters
    ----------
    batch_size : int
        Number of events to accumulate before auto-flushing (default 20).
    flush_interval_seconds : float
        Maximum time (seconds) before a forced flush (default 60).
    """

    def __init__(
        self,
        batch_size: int = 20,
        flush_interval_seconds: float = 60.0,
    ) -> None:
        self._batch_size = batch_size
        self._buffer: list[dict[str, Any]] = []
        self._last_flush = time.monotonic()
        self._flush_interval = flush_interval_seconds
        self._flush_task: asyncio.Task[None] | None = None

    # ── public recorders ───────────────────────────────────────────

    def record_prediction(
        self,
        breed: str,
        confidence: float,
        recognized: bool,
        inference_time_ms: float,
        top_breeds: list[str] | None = None,
    ) -> None:
        """Record a prediction event."""
        self._append({
            "event_type": "prediction",
            "breed": breed,
            "confidence": round(confidence, 4),
            "recognized": recognized,
            "inference_time_ms": round(inference_time_ms, 1),
            "top_breeds": top_breeds or [],
            "timestamp": time.time(),
        })

    def record_contribution(
        self,
        contribution_type: str,
        breed_name: str,
        species: str,
        image_count: int,
        result: str,
    ) -> None:
        """Record a contribution submission event.

        *result* is one of ``"submitted"``, ``"duplicate_flagged"``, ``"error"``.
        """
        self._append({
            "event_type": "contribution",
            "contribution_type": contribution_type,
            "breed_name": breed_name,
            "species": species,
            "image_count": image_count,
            "result": result,
            "timestamp": time.time(),
        })

    def record_breed_search(
        self,
        query: str,
        result_count: int,
    ) -> None:
        """Record a breed search event."""
        self._append({
            "event_type": "breed_search",
            "query": query,
            "result_count": result_count,
            "timestamp": time.time(),
        })

    # ── internal ───────────────────────────────────────────────────

    def _append(self, event: dict[str, Any]) -> None:
        self._buffer.append(event)
        if len(self._buffer) >= self._batch_size:
            self._schedule_flush()
        elif (time.monotonic() - self._last_flush) >= self._flush_interval:
            self._schedule_flush()

    def _schedule_flush(self) -> None:
        try:
            loop = asyncio.get_running_loop()
            if self._flush_task is None or self._flush_task.done():
                self._flush_task = asyncio.create_task(self._do_flush())
        except RuntimeError:
            pass

    async def _do_flush(self) -> None:
        if not self._buffer:
            return

        batch = self._buffer[:]
        self._buffer.clear()
        self._last_flush = time.monotonic()

        try:
            db = await get_database()
            await db[ANALYTICS_EVENTS].insert_many(batch, ordered=False)
            logger.debug("Flushed %d analytics events", len(batch))
        except RuntimeError:
            pass  # DB not configured — events are lost silently
        except Exception:
            logger.exception("Failed to flush analytics events (%d lost)", len(batch))

    async def flush(self) -> None:
        """Force-flush the buffer immediately."""
        await self._do_flush()


# ── Singleton ─────────────────────────────────────────────────────

analytics = AnalyticsRecorder()
