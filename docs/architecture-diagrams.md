# Architecture Diagrams

All diagrams are written in [Mermaid](https://mermaid.js.org/) and render
natively on GitHub (in the repo browser, not just on GitHub.com docs).

1. [Overall System Architecture](#1-overall-system-architecture)
2. [Frontend Architecture](#2-frontend-architecture)
3. [Backend Architecture](#3-backend-architecture)
4. [AI Inference Pipeline](#4-ai-inference-pipeline)
5. [Training Pipeline](#5-training-pipeline)
6. [Database Schema](#6-database-schema)
7. [Authentication Flow](#7-authentication-flow)
8. [Prediction Workflow](#8-prediction-workflow)
9. [Deployment Architecture](#9-deployment-architecture)
10. [CI/CD Pipeline](#10-cicd-pipeline)

For prose descriptions of each component, see [ARCHITECTURE.md](../ARCHITECTURE.md)
and [docs/system-design.md](system-design.md).

---

## 1. Overall System Architecture

```mermaid
flowchart LR
    subgraph Clients
        U[User browser] 
        M[Mobile browser]
        C[curl / API clients]
    end

    subgraph Frontend["Next.js 16 frontend (App Router)"]
        PAGES[Landing / Identify / Results / Breeds / Compare / Contribute / History / Admin]
        SW[Services layer: axios + TanStack Query]
        UI[shadcn/ui + Tailwind + framer-motion]
    end

    subgraph Backend["FastAPI backend (Python 3.13)"]
        API[API layer<br/>auth · rate limits · validation]
        SVC[Services<br/>prediction · explainability · knowledge · analytics · retraining]
        CORE[Core<br/>config · security · middleware · cache · metrics]
        INF[Inference engine<br/>preprocess → HOG+SVM / EfficientNet-B0 → postprocess]
        EXPL[Grad-CAM explainer]
    end

    subgraph Data["Data stores"]
        MONGO[(MongoDB<br/>events · submissions · versions · users)]
        CLOUD[(Cloudinary<br/>images)]
        KB[(knowledge/breeds.json<br/>38 breed profiles)]
        MODEL[Checkpoints<br/>best_model.pth · svm_model.pkl]
    end

    subgraph Ops["Observability"]
        PROM[Prometheus /metrics]
        OTLP[OpenTelemetry exporter]
        LOGS[JSON logs]
    end

    U --> Frontend
    M --> Frontend
    C --> Backend
    Frontend -->|REST + multipart| Backend
    Backend --> MONGO
    Backend --> CLOUD
    Backend --> KB
    Backend --> MODEL
    Backend --> EXPL
    Backend --> PROM
    Backend --> OTLP
    Backend --> LOGS
```

---

## 2. Frontend Architecture

```mermaid
flowchart TB
    subgraph Pages["App Router pages (frontend/app/)"]
        LAND[Landing]
        IDENT[Identify — upload via react-dropzone]
        RES[Results — prediction + Grad-CAM + explanation]
        BREEDS[Breeds / Breed detail / Compare]
        CONT[Contribute — submit labeled photos]
        HIST[History]
        ADMIN[Admin — moderation, retrain, models]
        SETT[Settings / API status / About]
    end

    subgraph DataLayer["Data layer"]
        SERVICES[services/ — typed API client (axios)]
        HOOKS[hooks/ — useBreed, usePredict, useAnalytics…]
        QUERY[TanStack Query cache + retries]
    end

    subgraph Shared["Shared UI"]
        UI2[shadcn/ui components]
        THEME[next-themes dark mode]
        MOTION[framer-motion animations]
        TOAST[sonner notifications]
    end

    PAGES --> DataLayer
    DataLayer -->|fetch /api/v1| BACKEND[FastAPI]
    PAGES --> Shared

    subgraph Meta["Platform concerns"]
        SEC[Security headers + CSP via next.config.ts]
        SEO[sitemap.ts · robots.ts · metadata + OG image]
        PWA[manifest.webmanifest · apple-web-app]
        A11Y[focus rings · reduced-motion · ARIA]
    end

    PAGES --- Meta
```

---

## 3. Backend Architecture

```mermaid
flowchart TB
    subgraph HTTP["Middleware chain"]
        TH[TrustedHost] --> CORS[CORS]
        SECH[SecurityHeaders] --> RID[RequestContext / request-id]
        RID --> METRICS[MetricsMiddleware]
        METRICS --> GZIP[GZip] --> RLOG[LoggingMiddleware] --> APP
    end

    subgraph APP["FastAPI app"]
        subgraph Legacy["Root routes (backward-compatible)"]
            L_PRED[POST /predict]
            L_BREEDS[GET /breeds]
            L_ADMIN[POST /admin/*]
            L_ANALYTICS[GET /analytics/*]
        end
        subgraph V1["Versioned API — /api/v1 (envelope responses)"]
            V_HEALTH[health / startup-validation]
            V_META[metadata / version / model-info / breeds / config]
            V_PRED[predict · top3 · url · base64 · batch]
            V_EXPL[explain · explain-batch]
            V_SYS[metrics / system]
        end
    end

    subgraph SERVICES["Service layer"]
        PAPI[PredictionApiService]
        KNOW[BreedKnowledgeService]
        EXPLS[ExplainabilityService]
        ANREC[AnalyticsRecorder — batched, async]
        DSVC[DatasetVersionService]
        RSVC[RetrainingService]
        CSVC[CloudinaryService]
        AUTH[AUTH service + JWT]
    end

    subgraph INFER["Inference engine"]
        LOADER[ModelLoader — lazy, cached, semaphore-guarded]
        PRE[PreprocessingPipeline — resize/grayscale/denoise/normalize]
        B1[HOG + SVM backend]
        B2[EfficientNet-B0 backend]
        B3[ONNX backend]
        POST[Postprocessor — softmax stability · top-k]
    end

    subgraph DATA["Data access"]
        REPO[Repositories — breeds, contributions, users, datasets, models]
        CONN[Motor client — index sync on startup]
    end

    Legacy --> SERVICES
    V1 --> SERVICES
    SERVICES --> INFER
    INFER --> LOADER --> PRE --> B1 & B2 & B3 --> POST
    SERVICES --> DATA
    DATA --> CONN
    SERVICES --> EXPLS
    SERVICES --> ANREC --> DATA
    SERVICES --> CSVC
    SERVICES --> AUTH
```

---

## 4. AI Inference Pipeline

```mermaid
flowchart LR
    A[Upload / URL / base64] --> V{Validation}
    V -->|magic bytes| V2{Size / type}
    V2 -->|zip-bomb check| P[Preprocessing<br/>resize · grayscale · denoise · normalize]
    P --> R{Backend selection<br/>MODEL_BACKEND}

    R -->|hog_svm| HOG[Histogram of Oriented Gradients<br/>→ normalized vector]
    HOG --> SVM[RBF SVM classifier]
    SVM --> SM1[Platt-style softmax calibration]

    R -->|pytorch| CNN[EfficientNet-B0<br/>inference in thread pool]
    CNN --> SM2[Softmax + temperature]

    R -->|onnx| ONNX[ONNX Runtime session]
    ONNX --> SM3[Softmax]

    SM1 & SM2 & SM3 --> TOPK[Postprocess: top-K · confidence · latency]
    TOPK --> EXPL{Grad-CAM requested?}
    EXPL -->|yes| GC[Grad-CAM on last conv block<br/>→ heatmap + overlay]
    EXPL -->|no| OUT[PredictV1Response<br/>prediction · top3 · model · device · request_id]
    GC --> OUT
```

---

## 5. Training Pipeline

```mermaid
flowchart LR
    subgraph DataPrep
        RAW[Raw dataset<br/>Stanford Dogs + cat sets] --> SPLIT[Stratified split<br/>train/val/test 5143/1103/1103]
        APPROV[Approved contributions] --> SPLIT2[Versioned dataset merge<br/>DatasetVersionService 1.2.3 → bump]
        KB[38-breed knowledge base] --> LABELS[Label mapping]
    end

    SPLIT --> AUG[Augmentation<br/>MixUp α=0.2 · CutMix α=1.0]
    AUG --> STAGE1[Stage 1: train head<br/>lr 1e-3 · frozen backbone]
    STAGE1 --> STAGE2[Stage 2: fine-tune<br/>classifier 1e-4 · backbone 1e-5 · unfreeze 35%]
    STAGE2 --> EMA[EMA decay 0.999<br/>grad clip 1.0 · label smoothing 0.1]
    EMA --> EVAL[Evaluate — best val acc 0.9519]
    EVAL --> SAVE[Save checkpoint + training_metadata.json]
    SAVE --> DEPLOY[Deploy via admin models registry<br/>→ live swap at runtime]

    subgraph Classical
        C1[HOG extraction] --> C2[SVM train (sklearn)] --> C3[svm_model.pkl + scaler + encoder]
    end
```

---

## 6. Database Schema

```mermaid
erDiagram
    BREEDS ||--o{ PENDING_CONTRIBUTIONS : suggests
    USERS ||--o{ PENDING_CONTRIBUTIONS : submits
    BREEDS {
        string name PK
        string species
        string origin
        string temperament
        string care
        string health_issues
        string grooming_needs
        string diet
    }
    PENDING_CONTRIBUTIONS {
        ObjectId _id PK
        string image_url
        string suggested_breed FK
        string species
        string contributor_ip
        string status "pending|approved|rejected"
        string notes
        datetime created_at
    }
    APPROVED_CONTRIBUTIONS {
        ObjectId _id PK
        ObjectId original_contribution_id FK
        string image_url
        string breed FK
        string verified_by
        datetime verified_at
    }
    ANALYTICS_EVENTS {
        ObjectId _id PK
        string event_type "prediction|contribution|breed_search"
        string breed
        float confidence
        float latency_ms
        bool recognized
        datetime ts
    }
    DATASET_VERSIONS {
        ObjectId _id PK
        string version "1.2.3"
        int total_images
        int total_breeds
        string[] added_breeds
        string notes
    }
    MODEL_VERSIONS {
        ObjectId _id PK
        string version
        string kernel
        string model_path
        string dataset_version
        string status "active|staged"
    }
    USERS {
        ObjectId _id PK
        string email
        string username
        string hashed_password
        string role "user|admin|reviewer"
    }
```

Indexes (created automatically on startup): `pending_contributions(status, created_at)`,
`analytics_events(event_type, recognized)`, plus unique keys on
`users.email`, `model_versions.version`, `dataset_versions.version`.

---

## 7. Authentication Flow

```mermaid
sequenceDiagram
    participant FE as Admin UI
    participant API as FastAPI /admin /auth
    participant AUTH as AuthService
    participant DB as MongoDB users

    FE->>API: POST /auth/login {username, password}
    API->>AUTH: verify_credentials()
    AUTH->>DB: find_one({username})
    DB-->>AUTH: user (hashed_password)
    AUTH->>AUTH: bcrypt/pbkdf2 verify · check role
    alt Invalid credentials
        AUTH-->>API: 401
        API-->>FE: {"detail": "Invalid credentials"}
    else Valid
        AUTH-->>API: JWT (HS256) access token, expiry
        API-->>FE: {access_token, token_type}
    end

    FE->>API: GET /admin/contributions (Bearer JWT)
    API->>AUTH: validate_token(token)
    AUTH-->>API: claims (sub, role)
    alt AUTH_REQUIRED=true and invalid/expired
        API-->>FE: 401 / 403
    else Admin role confirmed
        API-->>FE: 200 moderation queue
    end
```

Auth is optional at runtime (`AUTH_REQUIRED`, default false for local dev);
production must set it to `true`. Rate limit: 10 attempts/min/IP on the auth
endpoint.

---

## 8. Prediction Workflow

```mermaid
sequenceDiagram
    participant FE as Frontend (Identify page)
    participant API as POST /api/v1/predict
    participant RL as Rate limiter
    participant ENG as Inference engine
    participant KB as Breed knowledge
    participant AN as AnalyticsRecorder
    participant MONGO as MongoDB

    FE->>API: multipart file upload
    API->>RL: check predict quota (30/min/IP)
    alt Quota exceeded
        RL-->>API: 429
        API-->>FE: 429 error envelope
    end
    API->>ENG: run_in_threadpool(preprocess + infer)
    ENG->>ENG: semaphore-guarded model call
    ENG-->>API: PredictionResult (top3, latency, model)
    API->>KB: get_breed(prediction)
    KB-->>API: breed profile
    API->>AN: record_prediction(...) — buffered
    AN-->>MONGO: batched insert_many (background flush)
    API-->>FE: PredictV1Response + breed_information
```

---

## 9. Deployment Architecture

```mermaid
flowchart TB
    subgraph Edge
        DNS[DNS / CDN]
        FEH[Next.js standalone<br/>static + Node server]
    end

    subgraph BackendHost["Backend host (Render / VPS / Docker)"]
        NGINX[Reverse proxy<br/>forwarded-allow-ips=*]
        WORKERS[Gunicorn workers ×2<br/>uvicorn async workers]
        APP2[FastAPI app]
        WARM[Startup: load model + warmup pass]
        RATE[In-memory rate limiter per worker]
    end

    subgraph Stores
        MDB[(MongoDB Atlas / self-hosted)]
        CDN2[(Cloudinary CDN)]
    end

    subgraph Observability
        PROM2[/metrics scrape]
        OTEL2[OTLP exporter]
        LOG2[Structured logs → collector]
    end

    DNS --> FEH --> NGINX --> WORKERS --> APP2
    APP2 --> WARM
    APP2 --> MDB
    APP2 --> CDN2
    APP2 --> RATE
    APP2 --> PROM2
    APP2 --> OTEL2
    APP2 --> LOG2
```

Scaling notes: workers are memory-bound with the PyTorch backend (~1–2 GB
resident per worker) — 2 workers need ≥ 16 GB. For horizontal scaling, swap
the in-memory rate limiter/cache for Redis (`app/core/redis_rate_limit.py`).

---

## 10. CI/CD Pipeline

```mermaid
flowchart LR
    PUSH[push / PR → main] --> TRIGGER{Trigger}

    TRIGGER -->|code| BT[backend-tests<br/>Python 3.13 · pip cache]
    TRIGGER -->|code| FC[frontend-checks<br/>node 20 · npm ci]
    TRIGGER -->|all| SS[security-scan<br/>pip-audit + npm audit — advisory]

    BT --> BTTEST[pytest -q<br/>357 tests · coverage gate ≥ 75%]
    BTTEST --> XML[coverage.xml artifact]

    FC --> LINT[eslint] --> TC[tsc --noEmit] --> VT[vitest · 40 tests] --> BUILD[next build]

    BT --> DOCKER[docker-build<br/>buildx + GHA cache]
    DOCKER --> IMG[petinsight-api image]
```
