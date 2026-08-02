"""Thread-safe, optional in-process caching.

Used to cache class labels, breed metadata, preprocessed pipelines and
backend sessions so repeated disk reads and reconstructions are avoided.
The model itself is cached by :class:`ModelLoader` (singleton), never here.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class InferenceCache:
    """Dict-backed cache with optional TTL and a lock-free fast path.

    Thread-safety: all mutations happen under an ``RLock``; reads that hit
    an existing, non-expired key bypass the lock via the GIL-safe
    ``dict.get`` fast path.
    """

    def __init__(self) -> None:
        self._data: dict[str, tuple[float | None, Any]] = {}
        self._lock = threading.RLock()

    def get(self, key: str) -> Any | None:
        entry = self._data.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if expires_at is not None and time.monotonic() > expires_at:
            self._data.pop(key, None)
            return None
        return value

    def set(self, key: str, value: Any, ttl_seconds: float | None = None) -> None:
        expires_at = time.monotonic() + ttl_seconds if ttl_seconds is not None else None
        with self._lock:
            self._data[key] = (expires_at, value)

    def get_or_set(self, key: str, factory: Callable[[], T], ttl_seconds: float | None = None) -> T:
        """Return a cached value or compute and cache it (under lock)."""
        cached = self.get(key)
        if cached is not None:
            return cached
        with self._lock:
            cached = self.get(key)  # double check under lock
            if cached is not None:
                return cached
            value = factory()
            expires_at = time.monotonic() + ttl_seconds if ttl_seconds is not None else None
            self._data[key] = (expires_at, value)
            return value

    def pop(self, key: str) -> Any | None:
        with self._lock:
            entry = self._data.pop(key, None)
        return entry[1] if entry else None

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)
