# Architecture

PetInsight AI follows a **three-tier architecture** with a clear separation between the frontend (presentation), backend API (application logic), and database (persistence). The ML training pipeline operates as a separate offline process.

---

## System Overview

```
┌──────────────────────────────────────────────────────────────────────────┐
│                             Vercel                                       │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │                     Next.js Application                           │  │
│  │                                                                    │  │
│  │   ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────┐ │  │
│  │   │ Landing  │  │ Identify │  │  Breeds  │  │   Admin          │ │  │
│  │   │          │  │          │  │  Catalog │  │   Dashboard      │ │  │
│  │   ├──────────┤  ├──────────┤  ├──────────┤  ├──────────────────┤ │  │
│  │   │ Hero     │  │ Dropzone │  │ Search   │  │ Tabs / Detail    │ │  │
│  │   │ Features │  │ Results  │  │ Cards    │  │ Retrain / Models │ │  │
│  │   │ HowItWrk │  │          │  │          │  │                  │ │  │
│  │   └──────────┘  └──────────┘  └──────────┘  └──────────────────┘ │  │
│  │                                                                    │  │
│  │   Axios API Client (services/api/client.ts)                        │  │
│  └────────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────┬─────────────────────────────────────────┘
                                 │ HTTPS
                                 │ NEXT_PUBLIC_API_URL
                                 │
┌────────────────────────────────┴─────────────────────────────────────────┐
│                             Render                                       │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │                    FastAPI Application                             │  │
│  │                                                                    │  │
│  │  ┌─ Middleware ─────────────────────────────────────────────────┐  │  │
│  │  │  GZip  │  CORS  │  Logging  │  Rate Limiter                  │  │  │
│  │  └──────────────────────────────────────────────────────────────┘  │  │
│  │                                                                    │  │
│  │  ┌─ API Layer ──────────────────────────────────────────────────┐  │  │
│  │  │  /health  /predict  /breeds  /compare  /contribute           │  │  │
│  │  │  /admin/*  /dataset  /model-info  /analytics/*               │  │  │
│  │  └──────────────────────────────────────────────────────────────┘  │  │
│  │                                                                    │  │
│  │  ┌─ Services ───────────────────────────────────────────────────┐  │  │
│  │  │  PredictionService    BreedKnowledgeService    DuplicateChk  │  │  │
│  │  │  DatasetVersionSvc    RetrainingService        AnalyticsSvc  │  │  │
│  │  └──────────────────────────────────────────────────────────────┘  │  │
│  │                                                                    │  │
│  │  ┌─ Database Repositories ──────────────────────────────────────┐  │  │
│  │  │  BreedRepo  PendingContribRepo  ApprovedContribRepo          │  │  │
│  │  │  ModelVersionRepo  DatasetVersionRepo                        │  │  │
│  │  └──────────────────────────────────────────────────────────────┘  │  │
│  └────────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────┬─────────────────────────────────────────┘
                                 │
                    ┌────────────┴────────────┐
                    │                         │
                    ▼                         ▼
           ┌──────────────┐          ┌──────────────┐
           │  MongoDB     │          │  Cloudinary  │
           │  Atlas       │          │  (images)    │
           └──────────────┘          └──────────────┘
```

---

## Component Details

### Frontend (Next.js App Router)

#### Pages

| Route | Type | Description |
|-------|------|-------------|
| `/` | Static | Landing page with Hero, Features, HowItWorks, Stats, CTA sections |
| `/identify` | Static | Image upload + breed prediction display |
| `/breeds` | Static | Searchable breed catalog |
| `/compare` | Static | Multi-select breed comparison |
| `/contribute` | Static | Contribution form (dynamic import) |
| `/about` | Static | Project information |
| `/admin` | Static (CSR) | Moderation dashboard with tabs, detail panel, retrain, model versions |

#### Key Patterns

- **Dynamic imports**: Heavy components (ContributionForm, HowItWorks, Stats, CTA) are loaded lazily via `next/dynamic` with Suspense boundaries
- **Static generation**: All routes are statically prerendered for fast TTFB
- **Memoization**: `FeatureCard`, `StepCard`, `StatCard`, `PageContainer`, `ModelVersionsTable`, `ReviewModal` use `React.memo`; admin handlers use `useCallback`
- **Service layer**: API calls are isolated in `services/endpoints/` modules, using a shared Axios singleton with auth interceptor and error normalization

#### Component Tree

```
RootLayout
├── JsonLd (structured data)
├── Navbar
├── <main>
│   ├── Landing (/)
│   │   ├── Hero (animated, health status badge)
│   │   ├── Features (grid of FeatureCards)
│   │   ├── HowItWorks (dynamic, steps with StepCards)
│   │   ├── Stats (dynamic, animated counters in StatCards)
│   │   └── CTA (dynamic)
│   ├── Identify (/identify)
│   │   └── PageContainer → upload zone
│   ├── Breeds (/breeds)
│   │   └── PageContainer → search + cards
│   ├── Compare (/compare)
│   │   └── PageContainer → multi-select + table
│   ├── Contribute (/contribute)
│   │   └── PageContainer → form (dynamic) + sidebar
│   ├── About (/about)
│   │   └── PageContainer → sections + JsonLd(Organization)
│   └── Admin (/admin, client)
│       ├── DatasetVersionBanner
│       ├── RetrainingPanel (dry-run / full)
│       ├── StatusTabs (tablist ARIA)
│       ├── ContributionList + DetailPanel
│       ├── ModelVersionsTable
│       └── ReviewModal (dialog ARIA)
└── Footer
```

### Backend (FastAPI)

#### Layer Architecture

```
Request → Middleware Stack → Router → Endpoint → Service → Repository → MongoDB
                              │
                              └→ Service → External (Cloudinary, local files)
```

#### Middleware Pipeline

1. **GZipMiddleware** — compresses responses >1 KB
2. **LoggingMiddleware** — logs method, path, status, duration, client IP (skips health checks)
3. **CORSMiddleware** — enforces allowed origins
4. **RateLimiter** — sliding-window per-IP limits (upload 20/min, predict 30/min, admin 60/min)

#### Startup Sequence (Lifespan)

```
configure_logging()
PredictionService() ← model preloaded (not lazy)
await db_manager.connect() ← MongoDB with pool tuning
                    ↓
         App ready to serve requests
```

#### Dependency Injection

- `get_database()` — FastAPI dependency returning the Motor async database handle
- Raises `RuntimeError` with clear message when MongoDB isn't configured
- Repositories are instantiated per-request with the injected database handle

### MongoDB Collections

| Collection | Purpose | Key Indexes |
|------------|---------|-------------|
| `breeds` | Structured breed data | `name` (unique), `species` |
| `pending_contributions` | User submissions awaiting review | `status`, `created_at` |
| `approved_contributions` | Reviewed & accepted contributions | `status`, `created_at` |
| `model_versions` | Trained model snapshots | `version` (unique), `created_at` |
| `dataset_versions` | Dataset provenance records | `version` (unique), `created_at` |
| `analytics_events` | Aggregated usage data | `event_type+timestamp`, `breed` |
| `users` | Future auth | `email` (unique), `username` (sparse) |

### ML Pipeline

See [ML_PIPELINE.md](ML_PIPELINE.md) for complete architecture of the training, evaluation, and retraining pipeline.

---

## Security Architecture

```
                     ┌─────────────────────┐
                     │   HTTPS (TLS)        │
                     │   Terminated at      │
                     │   Vercel / Render    │
                     └──────────┬──────────┘
                                │
                     ┌──────────┴──────────┐
                     │  CORS Validation     │
                     │  Backend checks      │
                     │  allowed origins     │
                     └──────────┬──────────┘
                                │
                     ┌──────────┴──────────┐
                     │  Rate Limiting       │
                     │  Per-IP sliding      │
                     │  window             │
                     └──────────┬──────────┘
                                │
                     ┌──────────┴──────────┐
                     │  Image Validation    │
                     │  Magic bytes check   │
                     │  MIME verification   │
                     │  Size enforcement    │
                     └──────────┬──────────┘
                                │
                     ┌──────────┴──────────┐
                     │  Input Sanitization  │
                     │  Strip HTML tags     │
                     │  Control chars       │
                     │  UUID filenames      │
                     └──────────┬──────────┘
                                │
                     ┌──────────┴──────────┐
                     │  Exception Handling  │
                     │  No stack traces     │
                     │  in responses        │
                     │  Logged server-side  │
                     └─────────────────────┘
```

---

## Performance Considerations

### Frontend

- Static generation for all routes (instant TTFB)
- Dynamic imports + Suspense for below-fold sections
- `React.memo` on pure presentational components
- `next/image` configured with AVIF/WebP, remote Cloudinary pattern
- Preconnect to `res.cloudinary.com`

### Backend

- ML model preloaded at startup (not lazy)
- `/model-info` cached by file mtime
- Async MongoDB driver (Motor) with connection pooling (`maxPoolSize=10`)
- GZip compression on responses >1 KB
- Logging middleware skips health-check paths
- Analytics events fire-and-forget via in-memory buffer + async flush
- **Inference concurrency**: `INFERENCE_MAX_CONCURRENCY` semaphore (default half the CPU cores) caps concurrent forward passes; `TORCH_NUM_THREADS` (default half the cores) sets intra-op threads — together they prevent CPU oversubscription (≈44% latency improvement at 10 concurrent predicts)
- **Analytics TTL cache** (`app/core/cache.py`): 30–60 s in-process cache over the dashboard aggregations; automatic expiry, bounded size — dashboard polls no longer re-run Mongo aggregations
- **Model metadata cache** (`InferenceCache`): `model_version`, class labels and breed metadata are read from disk once per process, not per request

---

## Caching Strategy

| Cache | Location | Lifetime | Invalidated by |
|-------|----------|----------|----------------|
| Analytics aggregations | `app/core/cache.py` `TTLCache` | 30–60 s TTL | Time (automatic) |
| `model_version`, labels | `InferenceCache` (per-loader) | Process lifetime | Process restart |
| Breed knowledge | `@lru_cache` on breed service | Process lifetime | Process restart |
| Model weights | `ModelLoader` singleton | Process lifetime | Process restart (deploy swaps image) |
| Image URLs (Cloudinary) | CDN edge | 24 h (`minimumCacheTTL`) | CDN config |

All caches are in-process: correct for 1–2 workers. Horizontal scaling with N workers
adds at most a TTL-sized staleness window for the analytics cache (30–60 s).

---

## Observability

- **Prometheus** `GET /metrics` (and `/api/v1/system/metrics`): request counts/latency with
  templated URL labels, predictions, errors, inference duration, model info gauge.
  Dedicated registry, gated by `ENABLE_METRICS`.
- **OpenTelemetry (optional)** `app/telemetry.py`: `OTEL_ENABLED=true` + `OTEL_EXPORTER_OTLP_ENDPOINT`
  enable OTLP HTTP trace export; every HTTP request gets a span from `MetricsMiddleware`.
  The SDK is *not* bundled — install `opentelemetry-sdk` + `opentelemetry-exporter-otlp` to activate;
  without it the hooks are no-ops.
- **Structured JSON logs** when `STRUCTURED_LOG=true`; `X-Request-ID` propagated through logs and responses.

---

## CI/CD

`.github/workflows/ci.yml` runs on push to `main`/`master` and PRs:

1. **Backend tests** — Python 3.13, `pytest` with coverage gate ≥ 75% (measured on the API/service surface; `pytest.ini` + `.coveragerc`).
   Model-dependent tests skip when no checkpoint is present (artifacts are gitignored);
   DB-backed tests tolerate a missing MongoDB.
2. **Frontend checks** — `lint`, `typecheck` (`tsc --noEmit`), `vitest run`, `next build`.
3. **Dependency security scan** (advisory) — `pip-audit` on `backend/requirements.txt`, `npm audit` on the frontend.
4. **Docker build** — multi-stage image built with GHA layer cache (torch `+cpu` wheels come
   from the PyTorch CPU index via `--extra-index-url` in the Dockerfile).

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| SVM + HOG (not deep learning) | Faster inference, interpretable features, lower memory footprint. Swappable by changing `_predict_proba()` |
| JSON-backed breed knowledge | Editable, git-trackable, no DB dependency for basic read operation. MongoDB migration possible via `_load_data()` override |
| Motor async MongoDB driver | Idiomatic with FastAPI async routes. Non-blocking I/O for database operations |
| Separate analytics collection | Zero impact on core application performance. Fire-and-forget writes with buffered flush |
| Models never auto-deployed | Admin must explicitly approve via `POST /admin/models/{id}/deploy`. Prevents accidental deployment of underperforming models |
| No auto-rejection on duplicates | Users receive candidates with match percentages and can force-submit. Preserves intent for edge cases |
| Magic-byte image validation | Prevents renamed `.exe` → `.jpg` attacks. Extension-only checks are insufficient |
| `@lru_cache` on breed service | Repeated lookups (e.g., same breed in comparison) skip JSON parsing |
| SSRF guard on URL fetching | Private/loopback/link-local/CGNAT/metadata ranges blocked at connect time and on every redirect hop; tests opt out via `URL_FETCH_ALLOW_PRIVATE` only |
| Semaphore-bounded inference | CPU thread oversubscription (concurrent forwards × torch threads > cores) was the top latency killer under load; bounding it cost ~nothing at qps 1 |
| Optional OTel over bundled SDK | Keeps the base install lean; hooks exist, operator installs the exporter when they need distributed traces |
| In-process TTL cache for analytics | Removes 6–8 Mongo aggregations per dashboard poll with zero infra; Redis swap-in documented if the app scales out |
