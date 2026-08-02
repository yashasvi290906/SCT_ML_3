# LinkedIn Project Description

Three lengths, one project. All facts are verifiable in the repo; no
exaggeration. Replace placeholders (`[link]`) before posting.

---

## Short version (≈150 words)

**PetInsight AI — explainable, production-shaped pet breed identification**

I built an open-source, end-to-end ML platform that identifies 37 dog and cat
breeds from a photo and explains *why* it made the call. An EfficientNet-B0
fine-tuned with two-stage training (label smoothing, MixUp/CutMix, EMA)
reaches 95.2% validation accuracy on CPU-only hardware, while a fast HOG+SVM
baseline covers low-resource deployments.

Every prediction ships with a Grad-CAM heatmap and a plain-language
explanation. The platform adds a community data flywheel — users submit
labeled photos, admins moderate, dataset versions bump, and retraining
improves the model.

Built with FastAPI, PyTorch, Next.js 16, and MongoDB: JWT auth, four-tier rate
limiting, upload/SSRF security validation, Prometheus + OpenTelemetry
observability, Docker, and a CI pipeline enforcing 357 tests at ≥75% coverage.

MIT licensed — code, docs, and system design are all in the repo: [link]

---

## Medium version (≈300 words)

**PetInsight AI — from "what breed is this dog?" to a deployable ML product**

Most ML portfolios stop at a notebook. I wanted a system that could actually
be deployed, contributed to, and explained — so PetInsight AI is a full
production-shaped platform: FastAPI backend, Next.js 16 frontend, MongoDB,
Docker, CI/CD, observability, and security hardening.

**The ML.** Two interchangeable inference backends behind one interface: a
classical HOG+SVM model for low-latency CPU hosts, and EfficientNet-B0
fine-tuned in two stages (frozen backbone head at 1e-3, then classifier 1e-4 /
backbone 1e-5 with 35% unfreeze). Regularization includes label smoothing,
MixUp and CutMix, EMA averaging, and gradient clipping — reaching 95.19% val
accuracy on a 5,143/1,103/1,103 split trained entirely on CPU.

**Explainability.** Every result includes a Grad-CAM (plus Grad-CAM++ and
HiResCAM) heatmap and a structured explanation — because a black-box breed
label is only useful if you can trust it.

**The product loop.** Users submit labeled photos; admins moderate; approved
images bump a versioned dataset; retraining produces a new model that is
deployed through a registry with rollback — a working data flywheel.

**Engineering rigor.** 357 backend and 40 frontend tests; CI enforces a 75%
coverage gate, lint, typecheck, production build, Docker build, and dependency
security audits. Inference is stress-tested: ~550 ms average, 674 ms p95 per
CPU prediction with stable throughput and bounded memory via a
semaphore-guarded thread pool. Uploads are validated by magic bytes (SSRF
guard included), auth is JWT with timing-safe credential checks, and metrics
are Prometheus-native with optional OpenTelemetry tracing.

Open source, MIT licensed, fully documented (system design, diagrams, API
reference, research draft): [link] — contributions welcome.

---

## Long technical article outline (5–7 min read)

### Title options
- *Designing an Explainable Pet Breed Identifier: From SVM to a Deployable AI Platform*
- *What I Learned Building an Open-Source AI Product: FastAPI, PyTorch, and a Data Flywheel*

### Outline

1. **The problem** — pet breed identification as a gateway to ML
   fundamentals (representation, calibration, explainability) and product
   thinking (community data, moderation, retraining).
2. **Why two models?** — classical vs deep: HOG+SVM as a fast, dependency-free
   baseline vs EfficientNet-B0 accuracy; the pluggable backend interface that
   made both cheap to support.
3. **Training on a CPU** — the two-stage fine-tuning recipe; why label
   smoothing + MixUp/CutMix + EMA matter at 5,143 images; reading the
   generalization gap; honest limits of small data.
4. **Explainability in production** — Grad-CAM variants, turning heatmaps into
   structured explanations users can read; why "recognized vs not" needs a
   confidence gate, not just a top-1 label.
5. **Architecture decisions** — async FastAPI + Motor (MongoDB); thread pools
   for CPU-bound inference; the semaphore that prevents memory blow-ups;
   batched analytics flushing; TTL caching that collapsed N dashboard polls to
   1 aggregation per 30 s.
6. **Security & ops** — magic-byte validation, SSRF guards, JWT with
   timing-safe comparison, rate limiting (and why in-memory is a conscious
   v1 trade-off with a Redis-ready pattern), Prometheus + OpenTelemetry,
   structured logs.
7. **Testing a real system** — 357 backend tests including race-condition
   tests; the 75% coverage gate; stress-test tooling with saved baselines
   (and the lesson: p95 tells you more than the average).
8. **Lessons learned** — things I'd do differently: queue-based retraining,
   ONNX export earlier, a bigger class set, and measuring explainability
   quality, not just heatmaps.

---

## Hashtags

`#MachineLearning #DeepLearning #FastAPI #PyTorch #ExplainableAI #ComputerVision
#OpenSource #MLOps #NextJS #Docker #DataEngineering #Portfolio`
