# Interview Preparation Guide

Questions and model answers for talking about PetInsight AI — from ML
fundamentals to system design. Each answer has a **core concept** part and a
**"in this project"** part so you can speak concretely.

> Honesty note: this project uses **MongoDB** (not PostgreSQL) and **no Redis
> or Celery at runtime** — the guide covers those technologies as interview
> topics, with explicit "what I would change" answers. Claiming to have used
> them would be an exaggeration; knowing how you'd adopt them is the strength.

---

## 1. CNNs

**Q: How does a CNN learn to classify images?**

A CNN stacks convolutional filters that learn local, translation-invariant
patterns — edges → textures → shapes → object parts — while pooling shrinks
spatial resolution and expands channels. The final feature map is flattened
and fed to fully connected layers; training adjusts filters via backpropagation
and gradient descent to minimize cross-entropy.

**In this project:** EfficientNet-B0's stem + MBConv blocks extract features;
the classifier head (GlobalAvgPool → dropout → linear) maps them to 37 breed
logits. I trained with label smoothing (0.1) because one-hot targets overfire
on fine-grained classes.

**Q: What is a convolution and why a 3×3 filter?**

A convolution is a sliding dot product between the image patch and a learned
kernel — a linear, shared-weight feature detector. 3×3 with padding keeps
spatial size and is cheap; stacking two 3×3 ≈ a 5×5 receptive field with 28%
fewer parameters.

## 2. EfficientNet

**Q: Why EfficientNet-B0?**

EfficientNet uses neural-architecture-search-optimized MBConv blocks with
squeeze-and-excitation and a compound scaling rule (depth/width/resolution).
B0 is tiny (5.3M params) yet strong — the right size for CPU inference
(~550 ms/prediction here). B3/ResNet50 were rejected: more parameters, more
latency, and at 5k images, accuracy gains were marginal.

**Q: What does the "0" in B0 mean?** It's the base network; B1–B7 scale it
with the compound coefficient. B0 keeps activations small enough for a
CPU-only deployment.

## 3. Transfer learning

**Q: How does transfer learning help with 5,143 images?**

ImageNet-pretrained filters already detect edges and textures, so the model
starts with a useful representation instead of random weights — dramatically
lower data requirements, faster convergence, and better generalization than
training from scratch on a small, domain-narrow dataset.

## 4. Fine-tuning

**Q: Walk me through your fine-tuning strategy.**

Two-stage schedule:
1. **Stage 1** — freeze the backbone, train only the new classifier head at
   lr 1e-3 (features adapt to the 37-class task cheaply).
2. **Stage 2** — unfreeze the last 35% of the backbone; classifier at 1e-4,
   backbone at 1e-5 (10× lower, so fine-grained features adjust without
   destroying pretrained ones).

Plus: label smoothing 0.1, MixUp α=0.2, CutMix α=1.0, EMA (0.999) of weights,
grad-clip 1.0, seed 42. Result: 95.19% val accuracy, 0.9519 vs 0.9501 final —
with a *negative* generalization gap, meaning regularization held.

**Q: How did you choose the learning rates?** The 1e-4/1e-5 ratio follows the
standard "head learns fast, backbone learns slowly" rule; 10× separation
between stages prevents catastrophic forgetting.

**Q: What's EMA and why use it?** Exponential moving average of weights across
steps — the averaged model is smoother and generalizes better than any single
step's weights. Decay 0.999.

## 5. Grad-CAM

**Q: Explain Grad-CAM.**

Grad-CAM produces a localization map for class *c*: take the class logit's
gradients w.r.t. the last convolutional feature map, global-average-pool them
into channel weights, compute a weighted sum of the feature maps, ReLU to keep
only positive contributions, and upsample to input size. It shows *where* the
model looked for class *c* — no extra parameters, one backward pass.

**Q: What are Grad-CAM++ and HiResCAM?** Grad-CAM++ weights pixels by second
derivatives to localize multiple instances; HiResCAM multiplies (not sums)
gradients and activations for sharper maps. All three are implemented and
selectable in `ml/pytorch/gradcam.py` — chosen to demonstrate the spectrum of
methods rather than ship only the default.

**Q: Limitations?** Grad-CAM localizes discriminative *regions*, not exact
pixels; it's class-conditional; small objects get blurry maps. We treat it as
an *explanation aid*, not ground truth — and gate it behind `recognized`.

## 6. FastAPI

**Q: Why FastAPI over Flask/Django?** Native `async`/`await`, Pydantic v2
validation + auto OpenAPI, high concurrency for I/O-bound work (our Mongo
events), typed request/response schemas that double as documentation.

**Q: How do you keep the event loop responsive during CPU-bound inference?**
`run_in_threadpool` — inference never runs on the loop. Health checks stay
sub-100 ms even while predictions are in flight (verified in stress tests).

**Q: What middleware do you run?** TrustedHost, CORS (env allow-list),
security headers, request-context/request-id, metrics, GZip, request logging.

## 7. Next.js

**Q: App Router vs Pages Router?** Server components by default, file-based
routing, streaming, and layout/loading/error conventions. We use `"use client"`
only where interactivity is needed (upload, charts, forms) — data fetching
stays typed through a services layer + TanStack Query for caching/retries.

**Q: How do you handle env at build vs runtime?** `NEXT_PUBLIC_API_BASE_URL`
at build time (Next.js inlines public env); backend secrets never reach the
client.

## 8. Docker

**Q: Walk me through the Dockerfile.** Multi-stage: dependency stage installs
pinned wheels (`--extra-index-url` for torch CPU builds — a real bug we hit
and fixed: `torch==2.13.0+cpu` doesn't resolve from PyPI alone), runtime stage
uses `python:3.13-slim`, non-root `appuser`, HEALTHCHECK, graceful shutdown,
`PYTHONUNBUFFERED=1`. `.dockerignore` shrinks the context ~1.5 GB → ~62 MB
(only the trained checkpoint ships).

## 9. PostgreSQL

**Q: You use MongoDB — why not PostgreSQL?** Two reasons: (1) the analytics
and moderation workloads are append-mostly, schema-flexible event docs —
Mongo's document model and horizontal read scaling fit; (2) Motor gives a
native *async* driver, which matches the async API. Trade-offs accepted:
no multi-document transactions (we don't need them — writes are single-doc
status transitions) and no joins (repositories encapsulate reads).

**Q: Would you migrate to Postgres?** If the analytics grew to require rich
aggregations/BI tooling, or if relational integrity mattered — but it would
cost async driver complexity and a rewrite of the event model. I'd first
re-architect around a dedicated analytics store rather than migrate
everything.

## 10. Redis

**Q: Where would Redis fit in this system?** Two places: (1) **rate limiting**
— the in-memory limiter is per-process; with N workers behind a proxy,
limits must be shared. The pattern exists in `app/core/redis_rate_limit.py`
(INCR + EXPIRE sliding window, atomic via Lua if needed). (2) **Cache** — the
analytics TTL cache is in-process; Redis would make it multi-process and add
invalidation control. It's a v1.1 roadmap item, not v1, because single-process
deployment is correct for the current footprint.

**Q: Why not use Redis today?** YAGNI — one more service to run, secure, and
pay for. The in-memory design is *honest* about its limits (documented), and
the swap is config-level.

## 11. Celery

**Q: Why is there no Celery/worker for retraining?** Retraining is rare and
operator-triggered; a synchronous endpoint with versioned artifacts is safe —
it never overwrites the live checkpoint (deploy is a separate, explicit step).
True async would matter when contributions trigger automatic retraining at
scale (roadmap v1.3: queue + dataset diffs). If I added Celery today, the
tasks would be: retrain, dataset versioning, analytics rollups.

## 12. Authentication

**Q: How does auth work?** `POST /auth/login` → JWT (HS256, short expiry).
Tokens carry role claims; admin routes require a valid token and admin role;
`AUTH_REQUIRED=true` is the production gate (otherwise 503). Credential
comparison is timing-safe (`hmac.compare_digest` over SHA-256 digests) and
runs the same path for unknown usernames to prevent timing enumeration. Auth
endpoint is rate-limited to 10/min/IP.

**Q: Why 503 when auth is unconfigured?** Failing closed: a "working" admin
endpoint with default credentials is worse than a clear error.

## 13. CI/CD

**Q: What's in your CI?** Four jobs on push/PR: backend tests (Python 3.13,
pip cache, pytest with a **≥ 75% coverage gate**), frontend checks (lint,
`tsc --noEmit`, vitest, `next build`), Docker build (buildx + GHA layer
cache), and an advisory dependency security scan (`pip-audit`, `npm audit`).

**Q: How do you handle model artifacts in CI?** Checkpoints are gitignored;
model-dependent tests skip cleanly without them, and the coverage gate
measures the API surface — so CI runs are deterministic on fresh runners.

## 14. Deployment

**Q: How would you deploy this for real?** Image → platform (Render config
exists; any Docker host works). Env: `AUTH_REQUIRED=true`, JWT secret,
`CORS_ORIGINS`, `TRUSTED_HOSTS`, Mongo URI. Frontend: standalone build with
`NEXT_PUBLIC_API_BASE_URL` pointing at the API domain. `--forwarded-allow-ips=*`
behind the proxy so rate limits see client IPs. Then: metrics endpoint scraped,
alerts on error rate/p95 latency, DB backups, and the release runbook.

**Q: How many workers?** With the CNN backend each worker holds ~1–2 GB —
2 workers need ≥ 16 GB. The SVM backend is the low-memory option. Memory is
the constraint, not CPU cores.

## 15. Scalability

**Q: What's your scaling plan, in order?** (1) ONNX export → 2–3× CPU
inference speedup; (2) Redis for shared rate limits/cache → more workers;
(3) queue retraining; (4) read replicas for analytics; (5) GPU inference node
if latency targets tighten. Throughput today is CPU-bound at ~15–17 req/s and
deliberately stable — concurrency 10 vs 50 barely moves it (the semaphore
trades peak throughput for bounded memory).

## 16. Explainability (product view)

**Q: How do you make an explanation trustworthy?** Four layers: (1) a
confidence gate (`recognized` flag below threshold — better "I'm not sure"
than a confident wrong answer); (2) Grad-CAM heatmap so users see the region;
(3) structured text ("focused on the ears and muzzle pattern…"); (4) model +
version surfaced in the response for auditability.

**Q: How would you *measure* explanation quality?** Human evaluation (do
explanations match regions experts point at?), sanity checks (correct-class
maps differ from wrong-class maps), and downstream behavior (do explanations
change user trust decisions?). None of these are automated yet — it's in the
research draft as future work, honestly labeled.

---

## Curveball questions (quick answers)

- **"Why not just use a cloud vision API?"** — Learning goal + cost + data
  ownership; this repo is an engineering demonstration, not a wrapper.
- **"Your model is trained on 5k images — why is that enough?"** — Transfer
  learning + heavy regularization; the 0.9519 val accuracy is on the held-out
  set, and the generalization gap is negative — but I'd never claim production
  robustness beyond the distribution (see limitations in the paper draft).
- **"What would you do with 10× more data?"** — Keep architecture, expand
  classes, use the queue for retraining, re-measure the gap — and publish
  honest before/after numbers.
- **"Did AI write this project?"** — The codebase is a mix of authored and
  tool-assisted work; be ready to explain *every* design decision in depth —
  that's what interviewers are actually testing.
