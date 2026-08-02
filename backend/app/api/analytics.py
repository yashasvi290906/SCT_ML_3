"""Analytics dashboard API — read-only aggregation over analytics_events.

All endpoints query the ``analytics_events`` collection and return
pre-computed aggregations suitable for dashboard visualisation.

The collection is populated asynchronously by ``AnalyticsRecorder``;
there is no blocking write path through these routes.

Responses are cached briefly in-process (TTL expiry) so dashboard
polls don't hammer the database; cache invalidation is automatic.
"""

from functools import wraps
from typing import Any, Callable

from fastapi import APIRouter, Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.cache import TTLCache
from app.database import get_database
from app.database.collections import ANALYTICS_EVENTS
from app.schemas.analytics import (
    AnalyticsOverviewResponse,
    ConfidenceBucket,
    ConfidenceDistributionResponse,
    EventCountResponse,
    LatencyResponse,
    PopularBreedsResponse,
    PredictionLatencyRow,
    BreedPopularityRow,
)

router = APIRouter(tags=["Analytics"], prefix="/analytics")

_response_cache = TTLCache(ttl_seconds=30.0, max_entries=64)


def _cached(ttl_seconds: float) -> Callable:
    """Cache an async endpoint's response by function name + args."""

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            key = f"{fn.__name__}:{sorted((k, str(v)) for k, v in kwargs.items() if k != 'db')}"
            cached = _response_cache.get(key)
            if cached is not None:
                return cached
            result = await fn(*args, **kwargs)
            _response_cache.set(key, result)
            return result

        return wrapper

    return decorator


@router.get(
    "/overview",
    response_model=AnalyticsOverviewResponse,
    summary="Analytics dashboard overview",
)
@_cached(ttl_seconds=30.0)
async def analytics_overview(db: AsyncIOMotorDatabase = Depends(get_database)):
    """Return a high-level summary of all tracked analytics."""

    coll = db[ANALYTICS_EVENTS]

    # ── Counts by event type ───────────────────────────────────────
    pipeline_counts = [
        {"$group": {"_id": "$event_type", "count": {"$sum": 1}}},
    ]
    counts_raw = await coll.aggregate(pipeline_counts).to_list(length=10)
    counts_map = {c["_id"]: c["count"] for c in counts_raw}
    total_predictions = counts_map.get("prediction", 0)
    total_contributions = counts_map.get("contribution", 0)
    total_searches = counts_map.get("breed_search", 0)

    # ── Recognised vs unrecognised ─────────────────────────────────
    pipeline_rec = [
        {"$match": {"event_type": "prediction"}},
        {"$group": {"_id": "$recognized", "count": {"$sum": 1}}},
    ]
    rec_raw = await coll.aggregate(pipeline_rec).to_list(length=2)
    rec_map = {r["_id"]: r["count"] for r in rec_raw}
    total_recognized = rec_map.get(True, 0)
    total_unrecognized = rec_map.get(False, 0)

    # ── Popular breeds (top 10) ────────────────────────────────────
    pipeline_pop = [
        {"$match": {"event_type": "prediction", "recognized": True}},
        {"$group": {"_id": "$breed", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
        {"$limit": 10},
    ]
    pop_raw = await coll.aggregate(pipeline_pop).to_list(length=10)
    popular = [BreedPopularityRow(breed=r["_id"], count=r["count"]) for r in pop_raw]

    # ── Confidence distribution (10 buckets 0–100) ─────────────────
    pipeline_conf = [
        {"$match": {"event_type": "prediction"}},
        {
            "$bucket": {
                "groupBy": {"$multiply": ["$confidence", 100]},
                "boundaries": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                "default": "other",
                "output": {"count": {"$sum": 1}},
            }
        },
    ]
    conf_raw = await coll.aggregate(pipeline_conf).to_list(length=12)
    bucket_map: dict[str, int] = {}
    for r in conf_raw:
        label = str(r["_id"]) if r["_id"] != "other" else "other"
        bucket_map[label] = r["count"]
    buckets = [
        ConfidenceBucket(range=f"{lo}-{hi}", count=bucket_map.get(str(lo), 0))
        for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50),
                       (50, 60), (60, 70), (70, 80), (80, 90), (90, 100)]
    ]

    # ── Average latency ────────────────────────────────────────────
    pipeline_lat = [
        {"$match": {"event_type": "prediction"}},
        {"$group": {"_id": None, "avg": {"$avg": "$inference_time_ms"}}},
    ]
    lat_raw = await coll.aggregate(pipeline_lat).to_list(length=1)
    avg_latency = lat_raw[0]["avg"] if lat_raw else 0.0

    # ── Unknown rate ───────────────────────────────────────────────
    total_pred = total_recognized + total_unrecognized
    unknown_rate = total_unrecognized / total_pred if total_pred > 0 else 0.0

    return AnalyticsOverviewResponse(
        counts=EventCountResponse(
            total_predictions=total_predictions,
            total_recognized=total_recognized,
            total_unrecognized=total_unrecognized,
            total_contributions=total_contributions,
            total_breed_searches=total_searches,
        ),
        popular_breeds=popular,
        confidence_distribution=buckets,
        avg_latency_ms=round(avg_latency, 1),
        unknown_rate=round(unknown_rate, 4),
    )


@router.get(
    "/counts",
    response_model=EventCountResponse,
    summary="Event counts",
)
@_cached(ttl_seconds=30.0)
async def event_counts(db: AsyncIOMotorDatabase = Depends(get_database)):
    """Return total counts for each event type."""
    coll = db[ANALYTICS_EVENTS]
    pipeline = [
        {"$group": {"_id": "$event_type", "count": {"$sum": 1}}},
    ]
    raw = await coll.aggregate(pipeline).to_list(length=10)
    m = {r["_id"]: r["count"] for r in raw}
    return EventCountResponse(
        total_predictions=m.get("prediction", 0),
        total_recognized=0,
        total_unrecognized=0,
        total_contributions=m.get("contribution", 0),
        total_breed_searches=m.get("breed_search", 0),
    )


@router.get(
    "/popular-breeds",
    response_model=PopularBreedsResponse,
    summary="Most identified breeds",
)
@_cached(ttl_seconds=60.0)
async def popular_breeds(db: AsyncIOMotorDatabase = Depends(get_database)):
    """Return the top 10 breeds by prediction count (recognized only)."""
    coll = db[ANALYTICS_EVENTS]
    pipeline = [
        {"$match": {"event_type": "prediction", "recognized": True}},
        {"$group": {"_id": "$breed", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
        {"$limit": 10},
    ]
    raw = await coll.aggregate(pipeline).to_list(length=10)
    return PopularBreedsResponse(
        breeds=[BreedPopularityRow(breed=r["_id"], count=r["count"]) for r in raw],
    )


@router.get(
    "/confidence-distribution",
    response_model=ConfidenceDistributionResponse,
    summary="Confidence score distribution",
)
@_cached(ttl_seconds=60.0)
async def confidence_distribution(db: AsyncIOMotorDatabase = Depends(get_database)):
    """Return predictions bucketed by confidence score (0–100)."""
    coll = db[ANALYTICS_EVENTS]
    pipeline = [
        {"$match": {"event_type": "prediction"}},
        {
            "$bucket": {
                "groupBy": {"$multiply": ["$confidence", 100]},
                "boundaries": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                "default": "other",
                "output": {"count": {"$sum": 1}},
            }
        },
    ]
    raw = await coll.aggregate(pipeline).to_list(length=12)
    bucket_map: dict[str, int] = {}
    for r in raw:
        label = str(r["_id"]) if r["_id"] != "other" else "other"
        bucket_map[label] = r["count"]
    buckets = [
        ConfidenceBucket(range=f"{lo}-{hi}", count=bucket_map.get(str(lo), 0))
        for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50),
                       (50, 60), (60, 70), (70, 80), (80, 90), (90, 100)]
    ]
    return ConfidenceDistributionResponse(buckets=buckets)


@router.get(
    "/latency",
    response_model=LatencyResponse,
    summary="Prediction latency over time",
)
@_cached(ttl_seconds=60.0)
async def latency(db: AsyncIOMotorDatabase = Depends(get_database)):
    """Return average prediction latency bucketed by date (last 30 days)."""
    coll = db[ANALYTICS_EVENTS]
    pipeline = [
        {"$match": {"event_type": "prediction", "inference_time_ms": {"$exists": True}}},
        {
            "$group": {
                "_id": {
                    "$dateToString": {"format": "%Y-%m-%d", "date": {"$toDate": {"$multiply": ["$timestamp", 1000]}}},
                },
                "avg_ms": {"$avg": "$inference_time_ms"},
                "count": {"$sum": 1},
            }
        },
        {"$sort": {"_id": -1}},
        {"$limit": 30},
    ]
    raw = await coll.aggregate(pipeline).to_list(length=30)
    return LatencyResponse(
        data=[PredictionLatencyRow(date=r["_id"], avg_ms=round(r["avg_ms"], 1), count=r["count"]) for r in raw],
    )
