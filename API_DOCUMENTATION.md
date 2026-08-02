# API Documentation

Base URL: `http://localhost:8000` (development) or `https://petinsight-api.onrender.com` (production)

---

## Table of Contents

- [Health & Status](#health--status)
- [Prediction](#prediction)
- [Breeds](#breeds)
- [Comparison](#comparison)
- [Contribution](#contribution)
- [Model](#model)
- [Dataset](#dataset)
- [Admin](#admin)
- [Analytics](#analytics)

---

## Health & Status

### `GET /`

Returns a welcome message with app metadata.

**Response `200`**

```json
{
  "message": "PetInsight AI Backend is Running",
  "version": "1.0.0",
  "environment": "production"
}
```

---

### `GET /health`

Simple health check for load balancers and monitoring.

**Response `200`**

```json
{
  "status": "healthy"
}
```

---

### `GET /startup-validation`

Deep validation checking model readiness, database connectivity, and Cloudinary configuration. Returns an overall status of `pass`, `degraded`, or `fail` along with individual check results.

**Response `200`**

```json
{
  "status": "pass",
  "model_loaded": true,
  "database_connected": true,
  "model_version": "1.0.0",
  "database_name": "petinsight_ai",
  "environment": "production",
  "checks": [
    {"check": "model", "status": "pass", "detail": "v1.0.0 loaded"},
    {"check": "database", "status": "pass", "detail": "Connected to petinsight_ai"},
    {"check": "cloudinary", "status": "pass", "detail": "Cloud: mycloud"}
  ]
}
```

---

### `GET /version`

Application version and metadata.

**Response `200`**

```json
{
  "name": "PetInsight AI",
  "version": "1.0.0",
  "description": "Backend API for PetInsight AI — pet breed identification and exploration",
  "environment": "production"
}
```

---

## Prediction

### `POST /predict`

Upload a pet image for breed identification. Supports JPEG and PNG files up to 10 MB.

**Request** — `multipart/form-data`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `file` | UploadFile | Yes | Pet image (JPG/PNG, max 10 MB) |

**Response `200` — Recognized**

When the top prediction exceeds the confidence threshold (default 60%):

```json
{
  "success": true,
  "recognized": true,
  "message": "Identified as Persian Cat with 94.2% confidence.",
  "prediction": {
    "breed": "Persian Cat",
    "confidence": 94.2,
    "top_predictions": [
      {"breed": "Persian Cat", "confidence": 94.2},
      {"breed": "Siamese Cat", "confidence": 3.1},
      {"breed": "Maine Coon Cat", "confidence": 1.8}
    ],
    "processing_time_ms": 45.2
  },
  "breed_information": {
    "name": "Persian Cat",
    "species": "cat",
    "origin": "Iran (Persia)",
    "...": "..."
  },
  "can_contribute": false
}
```

**Response `200` — Unrecognized**

When no prediction meets the confidence threshold:

```json
{
  "success": true,
  "recognized": false,
  "message": "We couldn't confidently identify this pet. The breeds below are rough guesses — your contribution can help us improve.",
  "prediction": {
    "top_predictions": [
      {"breed": "Persian Cat", "confidence": 42.1},
      {"breed": "Siamese Cat", "confidence": 28.3},
      {"breed": "Maine Coon Cat", "confidence": 15.7}
    ],
    "processing_time_ms": 42.8
  },
  "can_contribute": true
}
```

**Error Responses**

| Status | Description |
|--------|-------------|
| 400 | Invalid file (corrupt, wrong format, or incorrect magic bytes) |
| 413 | File exceeds maximum size (10 MB) |
| 503 | Model not loaded (run the training pipeline first) |

---

## Breeds

### `GET /breeds`

List all breeds with summary information.

**Response `200`**

```json
{
  "count": 8,
  "breeds": [
    {
      "name": "Golden Retriever",
      "species": "dog",
      "origin": "Scotland"
    }
  ]
}
```

---

### `GET /breed/{name}`

Get full details for a single breed by name. The name is matched case-insensitively with fuzzy fallback (prefix → word-intersection).

**Response `200`**

```json
{
  "name": "Persian Cat",
  "species": "cat",
  "origin": "Iran (Persia)",
  "country": "Iran",
  "lifespan": "12–17 years",
  "weight": "7–12 lbs",
  "height": "10–15 inches",
  "coat_type": "Long, dense, silky",
  "temperament": "Sweet, gentle, quiet",
  "energy_level": "Low",
  "trainability": "Medium",
  "exercise_needs": "Low — 15–20 minutes daily play",
  "grooming_needs": "High — daily brushing required",
  "health_issues": "Polycystic kidney disease, eye issues, dental problems",
  "diet": "High-quality protein-rich diet",
  "climate_suitability": "Indoor / Temperate",
  "apartment_friendly": true,
  "good_with_children": true,
  "good_with_other_pets": true,
  "interesting_facts": "Persian Cats are one of the oldest cat breeds.",
  "similar_breeds": ["Siamese Cat", "Maine Coon Cat"]
}
```

**Error Responses**

| Status | Description |
|--------|-------------|
| 404 | Breed not found |

---

### `POST /breeds/search`

Search breeds by keyword and optional filters.

**Request** — `application/json`

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `query` | string | `""` | Free-text keyword matched against name, temperament, and origin |
| `species` | string | — | Filter: `"cat"` or `"dog"` |
| `energy_level` | string | — | Filter: `"Low"`, `"Medium"`, `"High"` |
| `trainability` | string | — | Filter: `"Low"`, `"Medium"`, `"High"` |
| `apartment_friendly` | bool | — | Filter |
| `good_with_children` | bool | — | Filter |
| `good_with_other_pets` | bool | — | Filter |
| `limit` | int | `20` | Max results (max 100) |

**Response `200`**

```json
[
  {
    "name": "Persian Cat",
    "species": "cat",
    "...": "...",
    "similar_breeds": ["Siamese Cat", "Maine Coon Cat"]
  }
]
```

---

## Comparison

### `POST /comparison`

Compare two or more breeds side by side.

**Request** — `application/json`

```json
{
  "breeds": ["Persian Cat", "Siamese Cat", "Maine Coon Cat"]
}
```

**Response `200`**

```json
{
  "breeds": [
    {
      "breed": "Persian Cat",
      "details": {
        "name": "Persian Cat",
        "origin": "Iran (Persia)",
        "...": "..."
      }
    }
  ],
  "shared_traits": ["apartment_friendly", "good_with_children"]
}
```

---

## Contribution

### `POST /contribute`

Submit a contribution (images + breed information) for admin review.

**Request** — `multipart/form-data`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `contribution_type` | string | Yes | `"existing_breed"` or `"new_breed"` |
| `breed_name` | string | Yes | Breed name (max 100 chars) |
| `species` | string | Yes | `"cat"` or `"dog"` |
| `origin` | string | For new breeds | Origin (max 200 chars) |
| `description` | string | For new breeds | Description (max 2000 chars) |
| `notes` | string | No | Additional notes (max 1000 chars) |
| `force` | bool | No | Set `true` to bypass duplicate detection |
| `images` | File[] | Yes | Up to 5 images (JPG/PNG, max 10 MB each) |

**Response `200` — Submitted**

```json
{
  "success": true,
  "message": "Your new breed contribution has been received and is pending review. Thank you! (ID: abc123...)",
  "contribution_id": "abc123...",
  "possible_duplicates": []
}
```

**Response `200` — Duplicate Flagged**

```json
{
  "success": false,
  "message": "Possible duplicate detected: 'Persian Cat' ...",
  "contribution_id": null,
  "possible_duplicates": [
    {
      "breed_name": "Persian Cat",
      "species": "cat",
      "total_score": 0.9
    }
  ]
}
```

**Error Responses**

| Status | Description |
|--------|-------------|
| 400 | Validation error (missing fields, wrong species, invalid images) |
| 413 | File exceeds maximum size |

---

## Model

### `GET /model-info`

Return metadata about the currently loaded ML model. Data is read from `training_metadata.json` and cached by file modification time.

**Response `200`**

```json
{
  "version": "1.0.0",
  "training_date": "2026-07-28",
  "dataset": "Oxford Pets",
  "supported_breeds": ["Persian Cat", "Siamese Cat", "..."],
  "num_breeds": 37,
  "training_accuracy": 0.94,
  "validation_accuracy": 0.89,
  "kernel": "linear",
  "feature_extraction": {
    "method": "HOG",
    "orientations": 9,
    "pixels_per_cell": [8, 8],
    "cells_per_block": [3, 3]
  },
  "model_size_bytes": 524288
}
```

---

## Dataset

### `GET /dataset/version`

Return the current dataset version and history.

**Response `200`**

```json
{
  "version_number": "2.1.0",
  "timestamp": "2026-07-29T12:00:00Z",
  "added_images": 50,
  "added_breeds": ["Siberian Cat"],
  "total_images": 7399,
  "total_breeds": 8,
  "history": [{
    "version": "2.1.0",
    "added_images": 50,
    "added_breeds": ["Siberian Cat"]
  }]
}
```

---

## Authentication

Admin endpoints are protected by **JWT bearer tokens** (HS256). Tokens are
short-lived (expiry configurable via `JWT_EXPIRES_MINUTES`) and carry the
admin role claim.

### `POST /auth/login`

**Request**

```json
{
  "username": "admin",
  "password": "…"
}
```

**Response `200`**

```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIs…",
  "token_type": "bearer",
  "role": "admin",
  "username": "admin"
}
```

**Errors:** `401` invalid credentials · `429` rate limited (10/min/IP) ·
`503` auth not configured (production refuses to run with dev credentials —
set `ADMIN_USERNAME` / `ADMIN_PASSWORD`).

**Using the token**

```
Authorization: Bearer <access_token>
```

**Production gate:** `AUTH_REQUIRED=true` must be set; otherwise admin
endpoints return `503`. Credential comparison is timing-safe
(`hmac.compare_digest` on SHA-256 digests) — the same code path runs for
unknown usernames to prevent user-enumeration via timing.

---

## Admin

All admin endpoints require `Authorization: Bearer <token>` from
`POST /auth/login`, and return `401` without a valid token (or `503` when
`AUTH_REQUIRED=true` is not configured).

### `GET /admin/contributions`

List contributions with optional status filter and pagination.

**Query Parameters**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `status` | string | `"pending"` | `"pending"`, `"approved"`, `"rejected"`, `"needs_info"` |
| `page` | int | `1` | Page number |
| `page_size` | int | `20` | Items per page |

### `GET /admin/contributions/{id}`

Get full details for a single contribution.

### `POST /admin/contributions/{id}/approve`

Approve a contribution. Copies data to `approved_contributions` and records a dataset version.

**Request**

```json
{
  "reviewer": "admin-name"
}
```

### `POST /admin/contributions/{id}/reject`

Reject a contribution with a reason.

**Request**

```json
{
  "reviewer": "admin-name",
  "reason": "Blurry images, please resubmit with clear front-facing photos"
}
```

### `POST /admin/contributions/{id}/request-info`

Request additional information from the contributor.

**Request**

```json
{
  "reviewer": "admin-name",
  "reason": "Please provide the pet's age and weight"
}
```

### `POST /admin/retrain`

Run the retraining pipeline in dry-run (preview) or full (train + save) mode.

**Request**

```json
{
  "mode": "dry_run"
}
```

### `GET /admin/models`

List all trained model versions.

### `POST /admin/models/{id}/deploy`

Deploy a specific model version (admin approval gate). Deactivates all other versions.

**Request**

```json
{
  "reviewer": "admin-name"
}
```

---

## Analytics

All analytics endpoints are read-only and return aggregated data from the `analytics_events` collection.

### `GET /analytics/overview`

High-level summary of all tracked metrics.

**Response `200`**

```json
{
  "counts": {
    "total_predictions": 1520,
    "total_recognized": 1340,
    "total_unrecognized": 180,
    "total_contributions": 45,
    "total_breed_searches": 890
  },
  "popular_breeds": [
    {"breed": "Persian Cat", "count": 320}
  ],
  "confidence_distribution": [
    {"range": "0-10", "count": 5}
  ],
  "avg_latency_ms": 42.3,
  "unknown_rate": 0.118
}
```

### `GET /analytics/counts`

Raw event counts by type.

### `GET /analytics/popular-breeds`

Top 10 breeds by prediction count (recognized only).

### `GET /analytics/confidence-distribution`

Predictions bucketed by confidence score (10 buckets from 0–100%).

### `GET /analytics/latency`

Average prediction latency per day for the last 30 days.

> **Caching:** all analytics endpoints are cached in-process for 30–60 s
> (`app/core/cache.py`) — dashboard polls do not re-run MongoDB aggregations.

---

## Metrics & Monitoring

### `GET /metrics`

Prometheus metrics in text format (root path; also available under
`GET /api/v1/system/metrics`). Gated by `ENABLE_METRICS` (default `true`).

Exposed series include:

- `http_requests_total{method,path,status}` — request counter with templated paths
- `http_request_duration_seconds{method,path}` — latency histogram
- `predictions_total{source}` — prediction outcomes
- `errors_total{type,path}` — error counter
- `inference_duration_seconds` — model forward-pass histogram
- `model_info{name,version}` — loaded model gauge

### OpenTelemetry

Optional distributed traces via OTLP HTTP (`app/telemetry.py`): set
`OTEL_ENABLED=true` and `OTEL_EXPORTER_OTLP_ENDPOINT`, and install
`opentelemetry-sdk` + `opentelemetry-exporter-otlp`. Every HTTP request is
wrapped in a span. Without the SDK the hooks are no-ops.

---

## Error Handling

All errors follow a consistent format:

```json
{
  "detail": "Human-readable error message"
}
```

The `detail` field is a string (`str`) for single errors. For validation errors, it is an array of field-level errors:

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "breed_name"],
      "msg": "Field required",
      "input": null
    }
  ]
}
```

Stack traces are never returned in API responses — they are logged server-side with full context.

---

## Versioned API (`/api/v1`)

The production API is also mounted under the `/api/v1` prefix with stricter
envelope error responses. Legacy root routes remain for backward compatibility.

### Endpoint map

| v1 route | Notes |
|---|---|
| `GET /api/v1/health` | Liveness |
| `GET /api/v1/startup-validation` | Deep startup checks |
| `GET /api/v1/metadata/version` · `…/model-info` · `…/model` · `…/breeds` · `…/breeds/{name}` · `…/config` | Metadata & knowledge |
| `POST /api/v1/predict` · `…/top3` · `…/url` · `…/base64` · `…/batch` | Prediction (alias: `/predict-batch`) |
| `POST /api/v1/predict/explain` | Grad-CAM family |
| `POST /api/v1/explain` · `…/explain-batch` | Explainability service |
| `GET /api/v1/system/metrics` | Prometheus scrape endpoint |
| `GET /api/v1/metrics` | Metrics alias (config-gated) |

### v1 error envelope

```json
{
  "success": false,
  "error": {
    "code": "file_too_large",
    "message": "File exceeds the maximum allowed size",
    "details": {"max_size_bytes": 10485760}
  },
  "request_id": "7f3a9c2e…"
}
```

---

## Rate Limits

In-memory sliding-window limits per client IP (behind a proxy use
`--forwarded-allow-ips=*` so real IPs are seen):

| Tier | Limit | Endpoints |
|---|---|---|
| Auth | 10 / min | `POST /auth/login` |
| Predict | 30 / min | prediction endpoints (upload, url, base64, batch, explain) |
| Upload | 20 / min | `POST /contribute` |
| Admin | 60 / min | all `/admin/*` routes |

Exceeded limits return `429 Too Many Requests` with a `Retry-After` header.
The limiter is in-memory (per-process); the Redis-backed implementation in
`app/core/redis_rate_limit.py` is the drop-in for multi-worker deployments.

---

## Status Codes

| Code | Meaning |
|---|---|
| `200` | Success |
| `400` | Malformed request / validation error (envelope `code` for v1) |
| `401` | Missing or invalid JWT |
| `403` | Valid token, insufficient role |
| `404` | Unknown breed, contribution, or model id |
| `413` | Payload too large (files > 10 MB, batches over limits) |
| `415` | — (magic-bytes failures surface as `400 invalid_image`) |
| `422` | Pydantic validation failure (`detail` array) |
| `429` | Rate limit exceeded (`Retry-After` header) |
| `503` | Dependency not ready (model / MongoDB / auth config) |

Interactive docs: FastAPI serves Swagger UI at `/docs` and ReDoc at `/redoc`
with the full OpenAPI 3.1 schema (`/openapi.json`).
