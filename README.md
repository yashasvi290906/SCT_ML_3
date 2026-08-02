<p align="center">
  <img src="frontend/public/og-image.png" alt="PetInsight AI" width="720" />
</p>

<h1 align="center">PetInsight AI</h1>

<p align="center">
  <strong>AI-powered dog &amp; cat breed identification with explainable predictions</strong>
</p>

<p align="center">
  Upload a photo → instant breed prediction with confidence → Grad-CAM visual
  explanation → a full profile (temperament, care, health, grooming) — plus a
  community dataset pipeline that retrains the model on new labeled photos.
</p>

<p align="center">
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/python-3.13-blue" alt="Python 3.13" />
  <img src="https://img.shields.io/badge/FastAPI-0.140-009688" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Next.js-16-black" alt="Next.js 16" />
  <img src="https://img.shields.io/badge/React-19-61dafb" alt="React 19" />
  <img src="https://img.shields.io/badge/PyTorch-2.13-ee4c2c" alt="PyTorch" />
  <img src="https://img.shields.io/badge/MongoDB-Motor-47a248" alt="MongoDB (Motor)" />
  <img src="https://img.shields.io/badge/tests-357%20passed-2ea44f" alt="357 backend tests passing" />
  <img src="https://img.shields.io/badge/coverage-79%25-2ea44f" alt="79% test coverage" />
  <img src="https://img.shields.io/badge/model-95.2%25%20val%20acc-2ea44f" alt="EfficientNet-B0 95.2% val accuracy" />
  <img src="https://img.shields.io/badge/Docker-ready-2496ed" alt="Docker ready" />
</p>

<p align="center">
  <a href="#-features">Features</a> ·
  <a href="#-architecture">Architecture</a> ·
  <a href="#-ai-pipeline">AI Pipeline</a> ·
  <a href="#-getting-started">Getting Started</a> ·
  <a href="#-api-examples">API Examples</a> ·
  <a href="#-performance">Performance</a> ·
  <a href="#-roadmap">Roadmap</a> ·
  <a href="#-faq">FAQ</a>
</p>

---

## ✨ Why PetInsight?

PetInsight AI is a **production-shaped, end-to-end ML platform** — not a demo
notebook. It combines classical ML and deep learning, explainable AI, a
community-driven data flywheel, and a modern web stack into one coherent,
deployable system:

| Pillar | What it demonstrates |
|---|---|
| **Machine learning** | HOG + SVM baseline **and** a two-stage fine-tuned EfficientNet-B0 (95.2% val accuracy), MixUp/CutMix, EMA, label smoothing |
| **Explainable AI** | Grad-CAM heatmaps + structured, human-readable explanations for every prediction |
| **Full-stack engineering** | FastAPI + Next.js 16 + MongoDB, typed end-to-end |
| **DevOps** | Docker multi-stage, CI/CD with coverage gates, Prometheus + OpenTelemetry |
| **Data flywheel** | User-submitted photos → moderation → dataset versioning → retraining |
| **Security** | JWT auth, rate limiting, upload validation (magic bytes, SSRF guard), CSP/HSTS |

---

## 🚀 Features

- **Breed identification** — 37-class classifier (38 knowledge-base profiles)
  with two interchangeable backends: HOG+SVM (fast) and EfficientNet-B0 (accurate).
- **Explainable predictions** — every result ships with a Grad-CAM overlay and a
  plain-language explanation of *what the model looked at*.
- **Rich breed profiles** — temperament, care, health, grooming, and history from
  a structured knowledge base.
- **Breed comparison** — side-by-side profiles for up to 10 breeds.
- **Community contributions** — submit labeled photos; admins moderate; approved
  images flow into a versioned dataset and trigger retraining.
- **Admin suite** — JWT-protected moderation queue, model registry, retrain + deploy.
- **Analytics** — overview, popular breeds, confidence distribution, latency —
  with a TTL cache and Prometheus metrics.
- **Polished frontend** — App Router, React 19, dark mode, responsive, a11y
  (reduced motion, focus rings), PWA manifest, SEO/social metadata, security headers.
- **Observability** — Prometheus `/metrics`, optional OpenTelemetry tracing,
  structured JSON logs.

---

## 🏗 Architecture

```
                        ┌──────────────────────────────────────────┐
                        │              Next.js 16 (App Router)      │
                        │  Landing · Identify · Results · Breeds    │
                        │  Compare · Contribute · History · Admin   │
                        └───────────────┬──────────────────────────┘
                                        │ HTTPS (REST + multipart)
                                        ▼
                        ┌──────────────────────────────────────────┐
                        │            FastAPI (Python 3.13)          │
                        │  ┌──────────────┐  ┌───────────────────┐ │
                        │  │ API layer    │  │ Inference service │ │
                        │  │ auth, rate   │  │ preprocessing →   │ │
                        │  │ limits,      │  │ HOG+SVM /         │ │
                        │  │ validation   │  │ EfficientNet-B0   │ │
                        │  │              │  │ → Grad-CAM        │ │
                        │  └──────┬───────┘  └───────────────────┘ │
                        └─────────┼────────────────────────────────┘
                     ┌────────────┼───────────────┬──────────────────┐
                     ▼            ▼               ▼                  ▼
                MongoDB    Cloudinary    Prometheus / OTLP      Redis pattern
                (events,    (images)     (metrics, spans)      (rate limits)
                submissions)
```

Full diagram set (system, frontend, backend, inference, training, database,
auth, prediction flow, deployment, CI/CD) lives in
**[docs/architecture-diagrams.md](docs/architecture-diagrams.md)** — all Mermaid,
rendered natively on GitHub.

---

## 🧠 AI Pipeline

### Primary path (default)

```
upload ──► validate (magic bytes / size / zip-bomb) ──► preprocess
   ──► HOG feature extraction ──► trained SVM (rbf, C=…, gamma=…) ──►
   softmax calibration ──► top-K prediction + confidence
```

### Deep-learning path (variant)

```
upload ──► preprocess (resize 380×380, normalize) ──► EfficientNet-B0
   (transfer-learned, two-stage fine-tune) ──► softmax ──► prediction
   ──► Grad-CAM on the last conv block ──► heatmap + explanation
```

### Training recipe (`ml/pytorch/train.py`)

| Setting | Value |
|---|---|
| Architecture | EfficientNet-B0 (ImageNet weights) |
| Data split | 5,143 train / 1,103 val / 1,103 test (seed 42) |
| Stage 1 (head) | lr 1e-3, frozen backbone |
| Stage 2 (fine-tune) | classifier 1e-4, backbone 1e-5, unfreeze 35% |
| Regularization | label smoothing 0.1, MixUp α=0.2, CutMix α=1.0, EMA 0.999 |
| Grad clip | 1.0 max norm |
| Best val accuracy | **0.9519** |

Both backends plug into the same `InferencePredictor` interface, so the model
served at runtime is a configuration choice (`MODEL_BACKEND=pytorch|hog_svm|onnx`).

---

## 🛠 Technology Stack

**Backend**
- Python 3.13 · FastAPI 0.140 · Pydantic v2 · Uvicorn / Gunicorn
- PyTorch 2.13 (CPU) + torchvision · scikit-learn (SVM) · scikit-image · OpenCV
- Motor (async MongoDB) · Cloudinary · PyJWT · Redis client (pattern)
- prometheus-client · OpenTelemetry SDK · httpx

**Frontend**
- Next.js 16 (App Router) · React 19 · TypeScript 5 · Tailwind CSS 4 · shadcn/ui
- TanStack Query · React Hook Form + Zod · framer-motion · React Dropzone · sonner

**DevOps**
- Docker multi-stage (non-root, ~62 MB context) · Render (`render.yaml`) · GitHub Actions

---

## 📸 Screenshots & Demo

Screenshot and demo-video capture guidance (landing, upload flow, prediction +
Grad-CAM, analytics, admin, mobile, dark mode, error states) is in
**[docs/screenshots-and-demo.md](docs/screenshots-and-demo.md)**.

| Landing | Identify + Grad-CAM | Analytics |
|---|---|---|
| *capture per guide* | *capture per guide* | *capture per guide* |

---

## 🚦 Getting Started

### Prerequisites

- Python 3.13+
- Node.js 20+ / npm
- MongoDB (local or Atlas) — optional for read-only API; required for
  contributions, analytics, and admin
- ~2 GB RAM for the PyTorch backend (CPU)

### 1. Backend

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows   (POSIX: source .venv/bin/activate)
pip install -r requirements.txt

copy .env.example .env          # POSIX: cp .env.example .env — then edit

# CPU-only torch wheels (recommended on laptops):
# pip install torch==2.13.0+cpu torchvision==0.28.0+cpu \
#     --index-url https://download.pytorch.org/whl/cpu

uvicorn app.main:app --reload   # http://localhost:8000
```

OpenAPI docs: <http://localhost:8000/docs>

### 2. Frontend

```bash
cd frontend
npm install
cp .env.local.example .env.local   # set NEXT_PUBLIC_API_URL=http://localhost:8000
npm run dev                        # http://localhost:3000
```

### 3. Tests

```bash
# Backend (coverage gate >= 75% enforced by pytest.ini)
cd backend && pytest -q

# Frontend
cd frontend && npm run lint && npm run typecheck && npm test
```

---

## 🐳 Docker

```bash
docker build -t petinsight-api backend/
docker run --rm -p 8000:8000 \
  -e MONGO_URI=mongodb://host.docker.internal:27017/petinsight \
  -e AUTH_REQUIRED=false \
  petinsight-api
```

The image is multi-stage, runs as a non-root user, ships a healthcheck, and
includes the trained EfficientNet-B0 checkpoint. Build context is ~62 MB after
`.dockerignore` (model + knowledge base only).

---

## ☁️ Deployment

- **Render** — `backend/render.yaml` (web service, gunicorn, `--forwarded-allow-ips=*`
  so rate limits see real client IPs behind the proxy).
- **Docker / VPS** — the image above; `AUTH_REQUIRED=true`, `CORS_ORIGINS`, and
  `TRUSTED_HOSTS` must be set for production.
- **Frontend** — `npm run build` (standalone output); served by any static host;
  set `NEXT_PUBLIC_API_URL` at build time (`NEXT_PUBLIC_API_BASE_URL` in
  `next.config.ts` only configures the CSP `connect-src`).

See [docs/system-design.md](docs/system-design.md) for deployment topology and
scaling notes, and the [Release Checklist](RELEASE_CHECKLIST.md) for a full go-live runbook.

---

## 📡 API Examples

Base URL `http://localhost:8000` (v1 routes are also mounted under `/api/v1`).

**Identify a breed**

```bash
curl -s -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: multipart/form-data" \
  -F "file=@dog.jpg"
```

```json
{
  "success": true,
  "prediction": "Labrador Retriever",
  "confidence": 93.41,
  "top3": [
    {"breed": "Labrador Retriever", "confidence": 93.41, "rank": 1},
    {"breed": "Golden Retriever", "confidence": 4.02, "rank": 2},
    {"breed": "Chesapeake Bay Retriever", "confidence": 0.87, "rank": 3}
  ],
  "latency_ms": 312.4,
  "timestamp": "2026-08-02T12:00:00Z",
  "model": "efficientnet_b0",
  "model_version": "1.2.0",
  "backend": "pytorch",
  "device": "cpu",
  "request_id": "7f3a…",
  "recognized": true,
  "message": "Identified as Labrador Retriever with 93.4% confidence.",
  "breed_information": {"name": "Labrador Retriever", "temperament": "…", "care": "…"},
  "image_size": [380, 380]
}
```

**Explain a prediction (Grad-CAM)**

```bash
curl -s -X POST http://localhost:8000/api/v1/predict/explain \
  -F "file=@dog.jpg"
# → heatmap (PNG), overlay, structured explanation text
```

**Breed profile & comparison**

```bash
curl http://localhost:8000/api/v1/metadata/breeds            # list all breeds
curl "http://localhost:8000/api/v1/metadata/breeds/Labrador%20Retriever"
curl -X POST http://localhost:8000/comparison \
  -H "Content-Type: application/json" \
  -d '{"breeds": ["Labrador Retriever", "Golden Retriever"]}'
```

**Health & metrics**

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/metrics          # Prometheus
curl http://localhost:8000/api/v1/metadata/version
```

**Admin (JWT)** — login for a token, then `Authorization: Bearer <token>` on
`/admin/contributions`, `/admin/contributions/{id}/approve`, `/admin/retrain`,
and `/admin/models` (see [API_DOCUMENTATION.md](API_DOCUMENTATION.md)).

Rate limits (per IP): predict 30/min · upload 20/min · admin 60/min · auth 10/min.

---

## 📁 Folder Structure

```
.
├── .github/workflows/          # CI: backend tests+coverage, frontend checks,
│                               #      docker build, dependency security scan
├── backend/
│   ├── app/
│   │   ├── api/                # routers (predict, breeds, admin, analytics…)
│   │   ├── core/               # config, security, middleware, rate limits, cache
│   │   ├── database/           # Motor client, collections, repositories
│   │   ├── services/           # inference, explainability, retraining, cloudinary…
│   │   ├── schemas/            # Pydantic request/response models
│   │   ├── preprocessing.py    # resize/grayscale/denoise/normalize pipeline
│   │   └── main.py             # app factory, lifespan, routing
│   ├── ml/
│   │   ├── pytorch/            # model.py, train.py, gradcam.py, checkpoints/
│   │   └── training/           # orchestrating pipeline (HOG+SVM path)
│   ├── scripts/                # stress_test.py, seed scripts
│   ├── knowledge/breeds.json   # 38-breed knowledge base
│   ├── tests/                  # 357 tests (pytest + pytest-asyncio)
│   └── Dockerfile · render.yaml · Procfile
├── frontend/
│   ├── app/                    # App Router pages (identify, results, breeds…)
│   ├── components/ · hooks/ · lib/ · services/ · types/
│   └── __tests__/              # 40 vitest tests
├── docs/                       # diagrams, system design, showcase & career docs
└── API_DOCUMENTATION.md · ARCHITECTURE.md · CONTRIBUTING.md · SECURITY.md
```

---

## 📊 Performance

Measured on a CPU-only host with the PyTorch backend (`backend/reports/stress_report.json`,
reproduce with `python scripts/stress_test.py`):

| Endpoint | Concurrency | avg | p95 | Throughput |
|---|---|---|---|---|
| `/api/v1/health` | 10 | 62 ms | 170 ms | 122 req/s |
| `/breeds` | 10 | 55 ms | 147 ms | 147 req/s |
| `/api/v1/predict` | 10 | 553 ms | 674 ms | 17.1 req/s |
| `/api/v1/predict/explain` | 10 | 4.25 s | 7.6 s | 1.3 req/s |
| `/api/v1/predict` | 50 | 3.04 s | 3.57 s | 14.9 req/s |

Prediction throughput is stable across concurrency levels (CPU-bound); the
semaphore guard prevents memory blow-ups (peak RSS 2.2 GB at concurrency 50 vs
957 MB at 10). Inference runs in a thread pool; analytics responses are TTL-cached
(30–60 s); model metadata and version are cached at load.

---

## 📈 Model Metrics

| Metric | Value |
|---|---|
| Architecture | EfficientNet-B0 (ImageNet init) |
| Classes | 37 |
| Train / val / test | 5,143 / 1,103 / 1,103 |
| Best val accuracy | **95.19%** |
| Final val accuracy | 95.01% |
| Image size | 380 × 380 |
| Classical baseline | HOG + RBF SVM (feature vector per image, sparsity-aware) |

*Both backends ship; the SVM path is the low-latency default, the CNN is the
accuracy option — benchmarked together in `ml/pytorch/evaluate.py`.*

---

## 🗺 Roadmap

- [ ] **v1.1** — Redis-backed rate limiting + cache (horizontal scaling)
- [ ] **v1.2** — ONNX export of EfficientNet for 3× faster CPU inference
- [ ] **v1.3** — Retraining-as-a-service (background job queue) with dataset diffs
- [ ] **v1.4** — Public contribution API + gamified moderation dashboard
- [ ] **v2.0** — 100+ breeds, animal detection pre-step, mobile camera mode
- [ ] **Later** — Active-learning sampling, model cards auto-generated per release

---

## ❓ FAQ

**Q: Is a GPU required?**
No. The CPU build (`torch …+cpu`) is the tested path; inference averages ~550 ms
per image on a laptop.

**Q: Does it need MongoDB?**
Prediction, breed profiles, and comparison work without a database. Contributions,
analytics, history, and admin endpoints require MongoDB.

**Q: Why both SVM and a CNN?**
The SVM + HOG path is ~2× faster with no torch dependency (great for edge hosts);
EfficientNet-B0 is more accurate. Both satisfy the same interface — the backend
is config-driven.

**Q: How do I add a breed or retrain?**
Approve contributions in the admin UI, then trigger `POST /admin/retrain`
(offline pipeline, logs training history to `ml/pytorch/checkpoints/`).

**Q: Where does the training data come from?**
Publicly available pet image datasets (Stanford Dogs and equivalent cat sets).
Contributions from the community extend it. See the [research draft](docs/research/paper-draft.md)
for exact sourcing and licensing notes.

---

## 👥 Contributing

Contributions are welcome — bugs, docs, features, and models. Please read
[CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md),
and check `.github/ISSUE_TEMPLATE/` before opening issues. Looking for a place to
start? See [docs/opensource-readiness.md](docs/opensource-readiness.md) for
good-first-issue suggestions.

---

## 📄 License

[MIT](LICENSE) © PetInsight AI. The dataset licenses apply to the data itself
(see `backend/datasets/` READMEs).
