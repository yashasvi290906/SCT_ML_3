"""Simple in-memory rate limiter for PetInsight AI.

Designed as a **preparation** layer — swap ``_InMemoryStore`` for a Redis
backend in production without changing the public interface.

Usage::

    from app.middleware.rate_limit import RateLimiter, rate_limit_store

    limiter = RateLimiter(store=rate_limit_store, max_requests=10, window_seconds=60)
    allowed, retry_after = limiter.check("client-ip-here")
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


class _InMemoryStore:
    """Thread-safe in-memory sliding-window store.

    Not suitable for multi-process deployments (use Redis instead).
    """

    def __init__(self) -> None:
        self._buckets: dict[str, list[float]] = defaultdict(list)

    def _purge(self, key: str, window: float) -> None:
        now = time.monotonic()
        cutoff = now - window
        self._buckets[key] = [t for t in self._buckets[key] if t > cutoff]
        if not self._buckets[key]:
            del self._buckets[key]

    def count(self, key: str, window: float) -> int:
        self._purge(key, window)
        return len(self._buckets.get(key, []))

    def increment(self, key: str) -> None:
        self._buckets[key].append(time.monotonic())

    def reset(self, key: str) -> None:
        self._buckets.pop(key, None)


rate_limit_store = _InMemoryStore()


@dataclass
class RateLimitResult:
    allowed: bool = True
    retry_after_seconds: float = 0.0
    remaining: int = 0
    limit: int = 0


class RateLimiter:
    """Sliding-window rate limiter.

    Parameters
    ----------
    store : _InMemoryStore
        Backing store (swap for Redis later).
    max_requests : int
        Maximum requests allowed within *window_seconds*.
    window_seconds : float
        Time window in seconds.
    """

    def __init__(
        self,
        store: _InMemoryStore | None = None,
        max_requests: int = 30,
        window_seconds: float = 60.0,
    ) -> None:
        self._store = store or rate_limit_store
        self._max = max_requests
        self._window = window_seconds

    def check(self, key: str) -> RateLimitResult:
        """Check whether *key* is allowed to make a request.

        If allowed, increments the counter.  Returns a ``RateLimitResult``
        with ``allowed``, ``retry_after_seconds``, ``remaining``, and
        ``limit`` fields.
        """
        current = self._store.count(key, self._window)
        remaining = max(0, self._max - current)

        if current >= self._max:
            oldest = self._store._buckets.get(key, [time.monotonic()])[0]
            retry_after = max(0.0, self._window - (time.monotonic() - oldest))
            return RateLimitResult(
                allowed=False,
                retry_after_seconds=round(retry_after, 1),
                remaining=0,
                limit=self._max,
            )

        self._store.increment(key)
        return RateLimitResult(
            allowed=True,
            retry_after_seconds=0.0,
            remaining=remaining - 1,
            limit=self._max,
        )

    @property
    def max_requests(self) -> int:
        return self._max

    @max_requests.setter
    def max_requests(self, value: int) -> None:
        self._max = value


# ── Pre-configured limiters ────────────────────────────────────────

upload_limiter = RateLimiter(
    max_requests=20,
    window_seconds=60.0,
)

predict_limiter = RateLimiter(
    max_requests=30,
    window_seconds=60.0,
)

admin_limiter = RateLimiter(
    max_requests=60,
    window_seconds=60.0,
)

auth_limiter = RateLimiter(
    max_requests=10,
    window_seconds=60.0,
)
