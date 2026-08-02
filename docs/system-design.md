# System Design — PetInsight AI

An engineering deep-dive into the platform: decisions, trade-offs, and the
reasoning behind them. For a quicker overview see [ARCHITECTURE.md](../ARCHITECTURE.md);
for diagrams see [architecture-diagrams.md](architecture-diagrams.md).

---

## 1. Goals & non-goals

**Goals**

- Identify dog/cat breeds from a photo with calibrated confidence and an
  explainable reason (Grad-CAM).
- Support a community data flywheel: users submit labeled photos → admins
  moderate → dataset versions bump → retraining improves the model.
- Operate on modest hardware (CPU-only laptops, ≤ 8 GB RAM) with predictable
  latency, and scale out cleanly later.
- Be fully open-source from day one: MIT license, clean CI, documented APIs.

**Non-goals (v1)**

- GPU training/inference; object detection (multi-pet images);
  user accounts beyond admins; multi-tenant SaaS features.

---

## 2. High-level design

```
Clients (browser/curl)
        │  REST + multipart
        ▼
┌──────────────────────────┐
│   FastAPI (async)        │  auth · rate limits · validation · middleware
│   ┌────────────────────┐ │
│   │ Services           │ │  prediction · explainability · knowledge ·
│   │ (sync under        │ │  analytics recorder · retraining · cloudinary
│   │  threadpool)       │ │
│   └────────────────────┘ │
└──────┬────────┬──────┬───┘
       ▼        ▼      ▼
   MongoDB   Cloudinary  Model checkpoints (filesystem)
```

The API is **async-first** (FastAPI + Motor) with CPU-bound inference
explicitly offloaded to worker threads via `run_in_threadpool` — the event
loop never blocks, so health checks and lightweight endpoints stay responsive
during inference storms.

---

## 3. Design decisions & trade-offs

| Decision | Trade-off | Rationale |
|---|---|---|
| **HOG + SVM as default backend** | Lower accuracy than CNN | ~2× faster, no torch runtime dependency; ideal for edge hosts and cold starts. Configurable per deployment. |
| **EfficientNet-B0 + two-stage fine-tune** | Heavier (380×380, ~550 ms CPU) | 95.2% val accuracy with a tiny footprint (5.3M params) vs B3/ResNet — the accuracy/latency sweet spot on CPU. |
| **MongoDB (Motor, async)** | No ACID transactions across collections | Flexible event documents (analytics), horizontal read scaling, native async driver. Data model is append-mostly. |
| **In-memory rate limits + TTL cache** | Not shared across processes | Zero-dependency, correct for 1–2 workers; Redis pattern shipped (`redis_rate_limit.py`) for horizontal scale. |
| **Synchronous retraining endpoint** | Blocks admin UX during training | Training is a rare, operator-triggered action; versioned model files make it safe. Queued jobs are roadmap v1.3. |
| **Both legacy root routes + `/api/v1`** | Duplication | Backward compatibility for earlier clients; v1 gets envelope errors + stricter schemas. |
| **Batch analytics flush** | Up to `flush_interval` staleness | Reduces Mongo writes ~N× (N = batch size 64) under load; TTL cache covers read side. |
| **Cloudinary for uploads** | External dependency | CDN delivery, moderation-friendly URLs, off-the-shelf transformations; disabled gracefully when unconfigured. |
| **Single repo (backend + frontend)** | Monorepo CI coupling | One PR per feature; unified docs; simple local dev. |

---

## 4. Scalability

**Current ceiling (CPU host, pytorch backend):**

- Prediction throughput is CPU-bound: ~15–17 req/s regardless of concurrency
  (10 vs 50) — the semaphore prevents queue-depth memory blow-up.
- RSS at concurrency 50: 2.2 GB peak; at 10: 957 MB → recommend 1 worker per
  8 GB RAM with the CNN backend, or use the SVM backend for more headroom.

**Scaling path (in order of impact):**

1. **ONNX export** of EfficientNet — 2–3× CPU speedup (roadmap v1.2).
2. **Redis rate limits + analytics cache** — unlock N workers behind a proxy
   (`--forwarded-allow-ips=*` already wired).
3. **Async task worker** for retraining (roadmap v1.3) — training leaves the
   request path entirely.
4. **Read replicas** for analytics/history; writes stay on primary.
5. **GPU inference node** for the CNN backend if latency targets tighten.

---

## 5. Fault tolerance

- **Graceful degradation**: model missing → 503 with clear detail; MongoDB
  down → read-only endpoints (predict, breeds, compare) keep working;
  Cloudinary unconfigured → uploads return `None` and callers fall back.
- **Startup validation** (`/startup-validation`) checks model, knowledge base,
  and DB connectivity with per-component status — orchestrators probe this,
  not just `/health`.
- **Semaphore-guarded inference** prevents OOM-kill under burst; bounded
  `max_retries` in the frontend data layer with exponential backoff.
- **Healthcheck** in the Docker image; gunicorn graceful shutdown
  (`timeout`, `graceful_timeout`) drains in-flight requests.
- **Model versioning**: `model_versions` collection + filesystem checkpoints
  mean a bad retrain is one config flip away from rollback (never overwrites
  the active checkpoint until `deploy`).

---

## 6. Caching strategy

| Layer | Cache | TTL | Invalidation |
|---|---|---|---|
| Model object + metadata | In-process `InferenceCache` (singleton, lazy) | ∞ | Explicit reload on model deploy |
| Prediction results | None (never cache user uploads) | — | — |
| Analytics `/overview`, `/counts` | In-process TTL cache | 30 s | Time-based |
| Analytics `/popular-breeds`, confidence, latency | In-process TTL cache | 60 s | Time-based |
| Breed knowledge | Loaded once into memory from `breeds.json` | ∞ | Restart |
| Model version file | Read once via `InferenceCache.get_or_set` | ∞ | Explicit |

The analytics cache keys on endpoint + kwargs (minus `db`), so concurrent
identical requests collapse to one pipeline execution (verified by tests that
assert aggregate call counts).

---

## 7. Background jobs

v1 has no persistent queue (roadmap v1.3). Jobs today:

| Job | Mechanism | Notes |
|---|---|---|
| Analytics flush | Asyncio task (interval + batch size, thread-safe buffer) | `AnalyticsRecorder.flush()` |
| Model warmup | Startup, best-effort (`loader.warmup()`) | One forward pass to allocate/prime |
| Index sync | Startup `ensure_indexes()` | Creates the documented index set |
| Retraining | Synchronous admin-triggered | Writes versioned artifacts; never mutates the live checkpoint |

---

## 8. AI pipeline

### 8.1 Preprocessing (`app/preprocessing.py`)

`resize (pad to square) → grayscale (for HOG) / RGB (for CNN) → histogram
equalization → denoise → normalize (ImageNet mean/std)`.

- All operations vectorized (numpy); `astype(copy=False)` avoids per-call
  copies; pipeline steps are memoized (built once).
- A thread pool (`max_workers`) parallelizes the preprocessing of batch
  uploads.

### 8.2 Backends

- **HOG + SVM**: HOG descriptor (orientations=9, pixels-per-cell=8,
  cells-per-block=2, block_norm=L2-Hys, transform_sqrt) → standardized vector →
  RBF SVM (probability=True) → Platt-calibrated probabilities.
- **PyTorch**: EfficientNet-B0 (ImageNet weights) → two-stage fine-tune
  (head at 1e-3, then classifier 1e-4 / backbone 1e-5 with 35% unfreeze) →
  label smoothing 0.1, MixUp 0.2, CutMix 1.0, EMA 0.999, grad clip 1.0 →
  best val accuracy **0.9519**.
- **ONNX**: same architecture exported to a runtime session (registered,
  tested, not the default).

### 8.3 Postprocessing & calibration

Softmax with numerically stable exponents (max-subtraction), top-K selection,
confidence threshold gate (`recognized` flag), latency + model metadata
attached per response.

### 8.4 Explainability

Grad-CAM family (gradcam, gradcam++, hirescam) on the last convolutional
block → heatmap resized to input → overlay PNG → structured explanation
(which regions, what the model focused on, confidence context).

---

## 9. Database design

Collections: `breeds`, `pending_contributions`, `approved_contributions`,
`analytics_events`, `dataset_versions`, `model_versions`, `users`.

- **Write pattern**: append-mostly events + status-transition docs — chosen to
  make the async Motor driver shine and avoid joins.
- **Indexes** (created idempotently at startup):
  `pending_contributions(status, created_at)` for the moderation queue;
  `analytics_events(event_type, recognized)` for overview aggregations;
  unique on `users.email`, `model_versions.version`, `dataset_versions.version`.
- **Schema discipline**: Pydantic schemas (`app/database/collections.py`)
  document every field; repositories encapsulate all queries.

---

## 10. Security decisions

- **Upload validation** — magic bytes, MIME sniffing, size cap (10 MB),
  zip-bomb ratio limits, decode-only-after-verify. Images are reprocessed by
  Pillow/OpenCV, never served from user content.
- **SSRF guard** — URL predictions and metadata fetches reject internal,
  loopback, link-local, and multicast targets before connecting.
- **Auth** — JWT (HS256, configurable secret, short expiry); admin endpoints
  gated by role; `AUTH_REQUIRED` production gate; auth rate limit 10/min/IP.
- **Transport & headers** — CSP/HSTS/X-Frame-Options/Referrer-Policy served
  by Next.js; CORS allow-list from env; trusted-host middleware.
- **Secrets** — nothing committed; `.env.example` documents every variable;
  `.gitignore` covers `.env*` at all levels.

---

## 11. Observability

- **Prometheus** `/metrics` (own registry — no default metrics leak): request
  count/duration by route, prediction counter, inference duration, model info
  gauge (`model_info{name,version}`).
- **OpenTelemetry** — optional (`OTEL_ENABLED`), lazy SDK import, HTTP span
  per request with route attributes; no-op when SDK absent.
- **Logging** — structured JSON, request-id correlation across middleware.

---

## 12. Deployment strategy

- **Docker**: multi-stage `python:3.13-slim`, non-root user, healthcheck,
  ~62 MB build context (only the trained checkpoint ships).
- **Render**: `render.yaml` web service (gunicorn + uvicorn workers,
  `--forwarded-allow-ips=*` for real client IPs).
- **Frontend**: Next.js standalone build, static + server output, env-injected
  API base URL.
- **CI/CD**: GitHub Actions — backend (tests + ≥75% coverage gate), frontend
  (lint/typecheck/test/build), docker build (GHA cache), advisory security
  scans. Releases follow Semantic Versioning with a changelog.

---

## 13. Known limitations (honest)

1. In-memory rate limiting is per-process (correct ≤ 2 workers).
2. Analytics staleness window 30–60 s in multi-process deployments.
3. Retraining blocks the admin request (queue planned).
4. 37 classes — fine-grained breeds (e.g. Rottweiler vs Boxer) remain the
   hardest errors; data imbalance skews confidences (see research draft).
5. No object detection: multi-pet photos confuse the model.
6. 2 workers require ≥ 16 GB host with the CNN backend.
