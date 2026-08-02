# PetInsight AI — Backend Architecture

Production-grade FastAPI inference service. Two route families coexist:

- **Legacy root API** (`/predict`, `/health`, `/version`, ...) — unchanged for
  backwards compatibility with the existing frontend.
- **Versioned API** (`/api/v1/*`) — new production endpoints: strict input
  validation, structured error envelope, request IDs, rate limiting,
  Prometheus metrics, readiness gating, and full observability.

The trained model (`ml/pytorch/checkpoints/best_model.pth`) and all inference
logic are reused as-is; the API layer only validates and orchestrates.

## Architecture

```
                      ┌────────────────────────────────────────────────┐
                      │               FastAPI application             │
                      │  (uvicorn / gunicorn+uvicorn worker)          │
                      └────────────────────────────────────────────────┘
                        │            │                 │
              ┌─────────▼──────┐   ┌─▼──────────────┐  │
              │ Middleware     │   │ Routers        │  │
              │  TrustedHost   │   │  /             │  │  legacy API (unchanged)
              │  CORS          │   │  /api/v1       │  │  new API
              │  RequestID     │   │                │  │
              │  SecurityHdr   │   └───────┬────────┘  │
              │  Metrics       │           │           │
              │  GZip          │   ┌───────▼────────┐  │
              │  Logging       │   │ Dependencies   │  │
              └────────────────┘   │  rate limits   │  │
                                   │  DI (app.state)│  │
                                   └───────┬────────┘  │
                                           │           │
                       ┌───────────────────▼───────────┴──────────┐
                       │ Orchestration services                  │
                       │  PredictionApiService                   │
                       │  ExplainApiService                      │
                       │  BreedKnowledgeService                  │
                       └───────────────────┬─────────────────────┘
                                           │
                    ┌──────────────────────┼───────────────────────┐
                    │                      │                        │
        ┌───────────▼───────────┐ ┌───────▼────────────┐ ┌─────────▼──────────┐
        │ InferencePredictor    │ │ ExplainabilityEngine│ │ Breed knowledge    │
        │ (torch, shares the    │ │ (GradCAM family)    │ │ + analytics        │
        │  model weights once)  │ └─────────────────────┘ └────────────────────┘
        └───────────────────────┘
```

Key property: the v1 and legacy prediction services share a single
`InferencePredictor` instance created at startup (`app/startup.py`), so the
model weights load exactly once per process.

## Versioned API (`/api/v1`)

| Method | Path                     | Description                                   | Rate limit |
|--------|--------------------------|-----------------------------------------------|------------|
| GET    | `/api/v1/health`         | 200 always; `status: ready|degraded`          | —          |
| GET    | `/api/v1/live`           | Liveness probe (200 if process is up)         | —          |
| GET    | `/api/v1/ready`          | Readiness: 503 `model_unavailable` until model loads | — |
| GET    | `/api/v1/version`        | App name + version                            | —          |
| GET    | `/api/v1/model-info`     | Model name, version, backend, device, class count, state | — |
| GET    | `/api/v1/config`         | Runtime configuration summary                 | —          |
| GET    | `/api/v1/breeds`         | All known breeds                              | —          |
| GET    | `/api/v1/breeds/{name}`  | Breed detail (404 envelope if unknown)        | —          |
| POST   | `/api/v1/predict`        | Multipart image → top-k predictions           | predict   |
| POST   | `/api/v1/predict/top3`   | Fixed top-3 convenience endpoint              | predict   |
| POST   | `/api/v1/predict/base64` | JSON `{image_base64}` → predictions           | predict   |
| POST   | `/api/v1/predict/url`    | JSON `{url}` → fetch + predict (502 on fetch failure) | predict |
| POST   | `/api/v1/predict/batch`  | Multi-file or ZIP upload → JSON / CSV / annotated ZIP | predict |
| POST   | `/api/v1/predict/explain`| GradCAM/GradCAM++/HiResCAM heatmap + overlay + card | predict |
| GET    | `/api/v1/metrics`        | Prometheus text exposition format             | admin     |

`predict` limit defaults to 30 req/min/IP, `upload` 20 req/min/IP, `admin`
60 req/min/IP (all configurable; disabled when `RATE_LIMIT_ENABLED=false`).

### Error envelope

All `/api/v1` errors use a stable machine-readable shape:

```json
{ "success": false, "error": { "code": "invalid_image", "message": "..." } }
```

Representative codes: `validation_error` (422), `invalid_image` (400),
`file_too_large` (413), `batch_too_large` (413), `bad_request` (400),
`rate_limited` (429, includes `Retry-After` header), `url_fetch_failed` (502),
`model_unavailable` (503), `not_found` (404). Legacy routes keep their
original `{"detail": ...}` shape.

### Request IDs

Every response carries `X-Request-ID` (echoed when the client supplies one,
otherwise a generated UUID). The ID is bound to the logging context and
included in every structured log line and metric label, enabling
request-correlation across logs and traces.

## Observability

- **Metrics** (`prometheus-client`): `http_requests_total{method,path,status}`,
  `http_request_duration_seconds`, `predictions_total{breed,recognized,source}`,
  `errors_total{type,path}`, `inference_duration_seconds`,
  `model_info{model,version,backend,device}`.
  Path labels collapse numeric segments (`/api/v1/breeds/{name}`).
- **Logging**: console or JSON-structured (`STRUCTURED_LOG=true`), always
  with `request_id`. Model loads and each prediction are logged.
- **Security headers**: `X-Content-Type-Options: nosniff`, frame denial,
  referrer policy, CSP, HSTS in production (`SECURITY_HEADERS_ENABLED`).
- **GZip** compresses responses over `GZIP_MIN_SIZE` bytes.

## Startup & shutdown

`app/startup.py` builds all services during lifespan:

1. Legacy `PredictionService` is created and its engine becomes the shared
   predictor for the v1 `PredictionApiService` (one model load).
2. `ExplainApiService` and `BreedKnowledgeService` are attached to
   `app.state`; rate-limit stores are initialised.
3. The `model_info` Prometheus gauge is set; model-load events are logged.
4. On shutdown, engines and the optional database connection are closed
   gracefully; uvicorn's `--timeout-graceful-shutdown` drains in-flight
   requests before exit.

## Deployment

### Docker

```bash
docker build -f backend/Dockerfile -t petinsight-api backend
docker run -p 8000:8000 --env-file backend/.env petinsight-api
```

- Runs as an unprivileged user; healthcheck probes `/api/v1/health`.
- 2 uvicorn workers, graceful shutdown (30 s drain).

### Render (blueprint)

`backend/render.yaml` — service `petinsight-api`, root dir `backend`,
gunicorn + uvicorn workers, healthcheck on `/api/v1/health`, secrets
(`MONGODB_URI`, Cloudinary keys) set via dashboard.

### Heroku / generic

`backend/Procfile`:

```
web: gunicorn app.main:app --workers 2 --worker-class uvicorn.workers.UvicornWorker --bind 0.0.0.0:$PORT --timeout 120 --graceful-timeout 30 --access-logfile -
```

Set `SERVER_WORKERS` or edit `--workers` to scale. Workers should match the
number of CPU cores (each process holds one copy of the model in memory).

## Testing

```
pytest backend/tests
```

177 passed, 1 skipped (onnx export is skipped without an explicit onnx file).

- `tests/test_api_v1.py` — 45 tests covering health/readiness, metadata,
  metrics, predict (file/base64/URL/batch/zip), explain, rate limiting,
  error envelopes, request IDs, security headers, legacy compatibility, and
  concurrent requests.
- `tests/test_inference.py`, `tests/test_prediction.py`, `tests/test_health.py`,
  `tests/test_breeds.py`, ... — existing engine/legacy suites, unchanged and
  passing.

## Configuration

All settings live in `app/core/config.py` (pydantic-settings, `.env`
aware). See `.env.example` for every variable and its default. Highlights:
`MODEL_PATH` (checkpoint, resolved relative to the backend root),
`MODEL_DEVICE`, `DEFAULT_TOP_K`, `CONFIDENCE_THRESHOLD`, `TRUSTED_HOSTS`,
`ENABLE_METRICS`, `METRICS_PATH`, `STRUCTURED_LOG`, `LOG_REQUEST_BODY`,
rate-limit knobs, and upload/fetch/batch caps.
