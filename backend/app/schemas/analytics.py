from datetime import datetime
from pydantic import BaseModel, Field


# ── Event types stored in MongoDB ───────────────────────────────────


class PredictionEvent(BaseModel):
    event_type: str = "prediction"
    breed: str
    confidence: float
    recognized: bool
    inference_time_ms: float
    top_breeds: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ContributionEvent(BaseModel):
    event_type: str = "contribution"
    contribution_type: str
    breed_name: str
    species: str
    image_count: int
    result: str  # "submitted" | "duplicate_flagged" | "error"
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class BreedSearchEvent(BaseModel):
    event_type: str = "breed_search"
    query: str
    result_count: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── Dashboard aggregation responses ─────────────────────────────────


class EventCountResponse(BaseModel):
    total_predictions: int = 0
    total_recognized: int = 0
    total_unrecognized: int = 0
    total_contributions: int = 0
    total_breed_searches: int = 0


class BreedPopularityRow(BaseModel):
    breed: str
    count: int


class PopularBreedsResponse(BaseModel):
    breeds: list[BreedPopularityRow]


class ConfidenceBucket(BaseModel):
    range: str
    count: int


class ConfidenceDistributionResponse(BaseModel):
    buckets: list[ConfidenceBucket]


class PredictionLatencyRow(BaseModel):
    date: str
    avg_ms: float
    count: int


class LatencyResponse(BaseModel):
    data: list[PredictionLatencyRow]


class AnalyticsOverviewResponse(BaseModel):
    counts: EventCountResponse
    popular_breeds: list[BreedPopularityRow]
    confidence_distribution: list[ConfidenceBucket]
    avg_latency_ms: float
    unknown_rate: float  # 0–1
