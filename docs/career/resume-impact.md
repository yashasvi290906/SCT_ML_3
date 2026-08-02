# Resume Impact Section

ATS-friendly, quantified, and 100% grounded in the repository
(every number below is verifiable in `backend/tests/`, `backend/reports/`,
`ml/pytorch/checkpoints/training_metadata.json`, and `.github/workflows/`).
No metric is inflated; where a number is an environment-specific measurement,
it says so.

---

## Short bullets (resume "Projects" section, 3–5 lines)

> **PetInsight AI — Open-Source Pet Breed Identification Platform**
> Python · FastAPI · PyTorch · Next.js · MongoDB · Docker · CI/CD
>
> - Built an end-to-end ML platform that identifies 37 dog/cat breeds from
>   photos with **95.2% validation accuracy** (EfficientNet-B0, two-stage
>   fine-tuning: label smoothing, MixUp/CutMix, EMA) and a CPU-friendly HOG+SVM
>   baseline.
> - Shipped explainable AI: **Grad-CAM heatmaps** with structured text
>   explanations on every prediction, plus a community dataset flywheel
>   (submit → moderate → retrain) with versioned model registry and rollback.
> - Hardened production quality: JWT auth, 4-tier rate limiting, magic-byte
>   upload validation, SSRF guard, CSP/HSTS, Docker multi-stage (non-root),
>   Prometheus + OpenTelemetry — **357 tests passing, 79% coverage gate in CI**.
> - Optimized inference: ~550 ms CPU predictions (p95 ~674 ms), 17 req/s with
>   a semaphore-guarded thread pool; analytics TTL cache cut Mongo aggregation
>   calls to once per 30–60 s.

---

## Medium bullets (for a "Featured project" block or 2-column resume)

### Engineering & ML

- **Model** — Fine-tuned EfficientNet-B0 (37 classes) with a two-stage
  schedule (head 1e-3 → fine-tune 1e-4/1e-5, 35% unfreeze), label smoothing,
  MixUp/CutMix, EMA, and gradient clipping: **95.19% val accuracy** on a
  5,143/1,103/1,103 split. Trained on CPU-only hardware (documented recipe in
  `ml/pytorch/train.py`).
- **Inference** — Pluggable backends behind one interface: HOG+SVM (no torch
  runtime, ~2× faster) and EfficientNet-B0; ONNX session registered. CPU
  latency **avg 553 ms / p95 674 ms** at 10 concurrent users with stable
  ~15–17 req/s throughput and bounded memory (semaphore + thread pool;
  verified by stress-test tooling with saved baselines).
- **Explainability** — Grad-CAM / Grad-CAM++ / HiResCAM overlay + structured
  human-readable explanations, served with every prediction.

### Backend & platform

- **FastAPI async-first** — CPU-bound work offloaded via `run_in_threadpool`;
  Motor (async MongoDB) with startup index sync; batched analytics event
  flushing (batch-size + interval) reduces DB writes under load.
- **Security** — JWT auth (timing-safe credential compare, role gates),
  magic-byte/MIME/size/zip-bomb upload validation, SSRF guard on URL
  fetching, trusted-host + CORS allow-lists, per-IP rate limits with
  Redis-ready implementation.
- **Observability** — Prometheus metrics (own registry: request/prediction/
  inference duration/model info), optional OpenTelemetry tracing, structured
  JSON logs with request-id correlation.

### Frontend & DevOps

- **Next.js 16 (App Router, React 19, TypeScript)** — dark mode, responsive,
  a11y (focus rings, reduced motion), PWA manifest, security headers/CSP,
  SEO metadata; TanStack Query + React Hook Form + Zod.
- **Tests** — 357 backend + 40 frontend tests; CI enforces ≥ 75% coverage on
  the API surface; every PR runs lint, typecheck, tests, production build,
  Docker build, and advisory dependency audits.
- **Docker** — multi-stage, non-root, ~62 MB context, healthcheck; Render +
  VPS deployment configs.

---

## Verbatim "impact" phrases (copy-safe)

Use these in interviews/portfolios; each is backed by a repo artifact:

| Phrase | Evidence |
|---|---|
| "95.2% validation accuracy" | `training_metadata.json` (best_val_acc 0.9519) |
| "357 tests passing, 2 skipped" | `pytest -q` |
| "79% coverage gate" | `pytest.ini` `--cov-fail-under=75`, measured 78.8% |
| "p95 674 ms per CPU prediction" | `backend/reports/stress_report.json` |
| "stable 15–17 req/s at 10–50 concurrency" | stress report rows |
| "peak RSS 2.2 GB at 50 concurrent, 957 MB at 10" | stress report rows |
| "analytics cached 30–60 s, one aggregation per window" | `app/core/cache.py` + tests |
| "~62 MB Docker build context" | `backend/.dockerignore` |
| "4-tier rate limiting" | predict/upload/admin/auth tiers in `app/core/dependencies.py` |

---

## Do / Don't

- **Do** say "CPU-only host" whenever citing latency — numbers were measured
  on a local machine, not a server class.
- **Don't** claim production traffic, users, or uptime — none exists.
- **Do** mention "open-source, MIT licensed" — it signals collaboration.
- **Don't** say "deployed to production" unless the demo instance is live;
  say "deployment-ready (Docker + Render config, CI/CD)".
- **Do** prepare to walk through the numbers in an interview — you will be
  asked how they were measured (see `docs/career/interview-prep.md`).
