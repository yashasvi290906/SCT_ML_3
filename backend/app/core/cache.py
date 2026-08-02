"""Thread-safe TTL cache for read-heavy endpoints.

In-process sliding cache with automatic expiry — no external service
required.  Suitable for single-process deployments; for multi-process
setups this can be swapped for Redis (see ``app/core/redis_rate_limit.py``
for the store pattern) without changing call sites.

Usage::

    from app.core.cache import TTLCache

    cache = TTLCache(ttl_seconds=30.0)
    value = cache.get_or_set("overview", compute_overview)

Caches entries expire automatically once older than ``ttl_seconds``;
when full, the soonest-expiring entry is evicted.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable


class TTLCache:
    """A small, thread-safe, expiring key-value store."""

    def __init__(self, ttl_seconds: float = 30.0, max_entries: int = 256) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._ttl = ttl_seconds
        self._max = max_entries
        self._store: dict[str, tuple[float, Any]] = {}
        self._lock = threading.RLock()

    def get(self, key: str) -> Any | None:
        """Return the cached value or ``None`` (expired entries removed)."""
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            expires_at, value = item
            if expires_at < time.monotonic():
                del self._store[key]
                return None
            return value

    def set(self, key: str, value: Any) -> None:
        """Store *value* under *key* with automatic TTL expiry."""
        with self._lock:
            if key not in self._store and len(self._store) >= self._max:
                oldest = min(self._store, key=lambda k: self._store[k][0])
                del self._store[oldest]
            self._store[key] = (time.monotonic() + self._ttl, value)

    def get_or_set(self, key: str, factory: Callable[[], Any]) -> Any:
        """Return the cached value, or compute + store via *factory*."""
        cached = self.get(key)
        if cached is not None:
            return cached
        value = factory()
        self.set(key, value)
        return value

    def clear(self) -> None:
        """Drop every entry (used by tests and manual invalidation)."""
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)
