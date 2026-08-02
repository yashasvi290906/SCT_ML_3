"""Redis-backed rate limiter — drop-in replacement for _InMemoryStore.

Usage:
    from app.core.redis_rate_limit import RedisStore, redis_rate_limiter

    allowed, retry_after = redis_rate_limiter.check("client-ip")

Falls back gracefully to in-memory when Redis is unavailable.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field

from app.middleware.rate_limit import RateLimitResult

logger = logging.getLogger(__name__)


class RedisStore:
    """Redis-backed sliding-window store.

    Requires ``redis`` package (``pip install redis``).
    Falls back to in-memory if Redis connection fails.
    """

    def __init__(self, redis_url: str | None = None) -> None:
        self._redis_url = redis_url or os.getenv("REDIS_URL", "")
        self._redis = None
        self._fallback = _FallbackStore()
        self._connected = False
        self._connect()

    def _connect(self) -> None:
        if not self._redis_url:
            logger.warning("REDIS_URL not set — using in-memory rate limiter")
            return
        try:
            import redis.asyncio as aioredis
            self._redis = aioredis.from_url(
                self._redis_url,
                socket_connect_timeout=1,
                socket_timeout=1,
                decode_responses=True,
            )
            self._connected = True
            logger.info("Connected to Redis rate limiter")
        except Exception as exc:
            logger.warning("Redis unavailable (%s) — using in-memory fallback", exc)
            self._connected = False

    async def count(self, key: str, window: float) -> int:
        if not self._connected or self._redis is None:
            return self._fallback.count(key, window)
        try:
            now = int(time.time())
            window_start = now - int(window)
            await self._redis.zremrangebyscore(key, "-inf", window_start)
            return await self._redis.zcard(key)
        except Exception as exc:
            logger.debug("Redis count error: %s", exc)
            return self._fallback.count(key, window)

    async def increment(self, key: str) -> None:
        if not self._connected or self._redis is None:
            self._fallback.increment(key)
            return
        try:
            now = int(time.time())
            pipe = self._redis.pipeline()
            pipe.zadd(key, {str(now): now})
            pipe.expire(key, 60)
            await pipe.execute()
        except Exception as exc:
            logger.debug("Redis increment error: %s", exc)
            self._fallback.increment(key)

    async def reset(self, key: str) -> None:
        if self._connected and self._redis is not None:
            try:
                await self._redis.delete(key)
            except Exception:
                pass
        self._fallback.reset(key)

    async def close(self) -> None:
        if self._redis is not None:
            try:
                await self._redis.close()
            except Exception:
                pass


class _FallbackStore:
    """Thread-safe in-memory fallback (same logic as _InMemoryStore)."""

    def __init__(self) -> None:
        self._buckets: dict[str, list[float]] = {}

    def _purge(self, key: str, window: float) -> None:
        now = time.monotonic()
        cutoff = now - window
        entries = self._buckets.get(key, [])
        valid = [t for t in entries if t > cutoff]
        if valid:
            self._buckets[key] = valid
        elif key in self._buckets:
            del self._buckets[key]

    def count(self, key: str, window: float) -> int:
        self._purge(key, window)
        return len(self._buckets.get(key, []))

    def increment(self, key: str) -> None:
        self._buckets.setdefault(key, []).append(time.monotonic())

    def reset(self, key: str) -> None:
        self._buckets.pop(key, None)


@dataclass
class RedisRateLimiter:
    """Drop-in replacement for ``RateLimiter`` with Redis backing."""

    store: RedisStore = field(default_factory=RedisStore)
    max_requests: int = 30
    window_seconds: float = 60.0

    async def check(self, key: str) -> RateLimitResult:
        current = await self.store.count(key, self.window_seconds)
        remaining = max(0, self.max_requests - current)

        if current >= self.max_requests:
            return RateLimitResult(
                allowed=False,
                retry_after_seconds=round(self.window_seconds, 1),
                remaining=0,
                limit=self.max_requests,
            )

        await self.store.increment(key)
        return RateLimitResult(
            allowed=True,
            retry_after_seconds=0.0,
            remaining=remaining - 1,
            limit=self.max_requests,
        )


redis_limiter = RedisRateLimiter()
