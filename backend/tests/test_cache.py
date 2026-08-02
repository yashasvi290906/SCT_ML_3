"""Tests for the in-process TTL cache and analytics endpoint caching."""

from __future__ import annotations

import time

import pytest

from app.api import analytics as analytics_api
from app.core.cache import TTLCache


class _FakeCursor:
    def __init__(self, rows):
        self._rows = rows
        self.calls = 0

    async def to_list(self, length=None):  # noqa: D102
        self.calls += 1
        return self._rows


class _FakeCollection:
    def __init__(self):
        self.aggregate_calls = 0

    def aggregate(self, pipeline):
        self.aggregate_calls += 1
        return _FakeCursor([])


class _FakeDB:
    def __init__(self):
        self.collection = _FakeCollection()

    def __getitem__(self, name):
        return self.collection


# ── TTLCache unit tests ──────────────────────────────────────────────


def test_cache_get_or_set_computes_once():
    cache = TTLCache(ttl_seconds=60)
    calls = []

    def factory():
        calls.append(1)
        return "value"

    assert cache.get_or_set("k", factory) == "value"
    assert cache.get_or_set("k", factory) == "value"
    assert len(calls) == 1


def test_cache_expiry_is_automatic():
    cache = TTLCache(ttl_seconds=0.15)
    cache.set("k", "v")
    assert cache.get("k") == "v"
    time.sleep(0.25)
    assert cache.get("k") is None
    assert len(cache) == 0  # expired entry purged on read


def test_cache_evicts_oldest_when_full():
    cache = TTLCache(ttl_seconds=60, max_entries=2)
    cache.set("a", 1)
    time.sleep(0.02)
    cache.set("b", 2)
    time.sleep(0.02)
    cache.set("c", 3)  # evicts "a" (oldest expiry)
    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3


def test_cache_clear():
    cache = TTLCache(ttl_seconds=60)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.clear()
    assert len(cache) == 0


def test_cache_rejects_non_positive_ttl():
    with pytest.raises(ValueError):
        TTLCache(ttl_seconds=0)


# ── Analytics endpoint caching ───────────────────────────────────────


@pytest.mark.asyncio
async def test_event_counts_cached_across_calls():
    analytics_api._response_cache.clear()
    db = _FakeDB()
    first = await analytics_api.event_counts(db=db)
    second = await analytics_api.event_counts(db=db)
    assert first is second, "second call must reuse the cached response object"
    assert db.collection.aggregate_calls == 1, "DB must be hit only once"


@pytest.mark.asyncio
async def test_endpoints_use_distinct_cache_keys():
    analytics_api._response_cache.clear()
    db = _FakeDB()
    counts = await analytics_api.event_counts(db=db)
    overview = await analytics_api.analytics_overview(db=db)
    assert counts is not overview
    assert db.collection.aggregate_calls == 6


@pytest.mark.asyncio
async def test_overview_returns_valid_schema():
    analytics_api._response_cache.clear()
    resp = await analytics_api.analytics_overview(db=_FakeDB())
    assert resp.counts.total_predictions == 0
    assert resp.popular_breeds == []
