# Presentation Deck — PetInsight AI

10–15 slides for interviews, hackathons, expo booths, or open-source demos.
Each slide below includes **on-slide text** and **speaker notes**. Total talk:
10–12 minutes at a calm pace; leave 5 minutes for Q&A.

---

## Slide 1 — Title

**PetInsight AI**
*Explainable pet breed identification — from photo to trusted prediction*

- Open source · FastAPI · PyTorch · Next.js · MongoDB
- "Show me why" — Grad-CAM on every result

**Notes:** 30 s. The hook: "What breed is that dog at the park? PetInsight
identifies it — and shows you the evidence, not just a label."

---

## Slide 2 — Problem

- Pet owners / shelters / vets face a knowledge gap: breed informs care,
  health risk, and behavior.
- Manual identification is unreliable — and online tools are black boxes.
- Misidentification has real consequences (wrong health screening).

**Notes:** 30 s. Frame breed ID as *fine-grained classification* — small
visual differences, big consequences.

---

## Slide 3 — Existing solutions

| Option | Problem |
|---|---|
| Cloud vision APIs | Black box, per-call cost, no explanation, data leaves your hands |
| Mobile apps | Closed datasets, no contribution loop, no API |
| Human experts | Slow, expensive, inconsistent |

**Gap:** an open, explainable, self-improving system.

**Notes:** 30 s. Position PetInsight against each; emphasize the "explainable
+ open + flywheel" differentiators.

---

## Slide 4 — Proposed system

- Upload a photo → prediction with calibrated confidence
- Grad-CAM heatmap + structured explanation
- 38-breed knowledge base (temperament, care, health)
- Community loop: submit → moderate → retrain → improve

**Notes:** 45 s. Walk the loop once; foreshadow the flywheel detail on slide 12.

---

## Slide 5 — System architecture

![Mermaid diagram — see docs/architecture-diagrams.md §1]

- Next.js 16 frontend ↔ FastAPI backend
- MongoDB (events, submissions, versions) · Cloudinary (images)
- Prometheus + OpenTelemetry · Docker · GitHub Actions

**Notes:** 60 s. Read the diagram top-down: client → API → services →
inference engine → stores. One line per box; don't read every label.

---

## Slide 6 — AI model: two backends, one interface

| | HOG + SVM | EfficientNet-B0 |
|---|---|---|
| Speed | ~2× faster, no torch | ~550 ms CPU / prediction |
| Accuracy | baseline | **95.19% val** |
| Runtime | scikit-learn | PyTorch (or ONNX) |

Config-driven swap (`MODEL_BACKEND`) behind one `InferencePredictor`.

**Notes:** 60 s. The lesson: architecture is a deployment decision, not a
religion. Also shows breadth — classical *and* deep learning.

---

## Slide 7 — Training on a budget

- 37 classes · 5,143 train / 1,103 val / 1,103 test (seed 42)
- Transfer learning + two-stage fine-tune
  - Stage 1: frozen backbone, head @ 1e-3
  - Stage 2: unfreeze 35%, classifier 1e-4 / backbone 1e-5
- Regularization: label smoothing 0.1 · MixUp · CutMix · EMA · grad-clip
- CPU-only training, fully reproducible (metadata JSON per run)

**Notes:** 60 s. Emphasize: at small data, *regularization beats
architecture*. Negative generalization gap = no overfit.

---

## Slide 8 — Explainability: Grad-CAM

- Grad-CAM / Grad-CAM++ / HiResCAM on the last conv block
- Heatmap → overlay → structured text explanation
- Confidence gate: "recognized vs not" — honesty over false confidence
- Model + version surfaced on every response (auditability)

**Notes:** 60 s. Live demo this slide if time allows (best slide to demo).

---

## Slide 9 — Demo

![upload → prediction → Grad-CAM loop]

- Photo in → top-3 with confidences → heatmap → breed profile → compare

**Notes:** 2 min live. Use one good photo; show dark mode + mobile in the last
30 s.

---

## Slide 10 — Engineering rigor

- 357 backend tests + 40 frontend tests; CI coverage gate ≥ 75%
- Upload validation: magic bytes, size, MIME, zip-bomb, SSRF guard
- JWT auth, timing-safe credential compare, 4-tier rate limiting
- Prometheus metrics + OpenTelemetry tracing + structured logs
- Stress-tested: p95 674 ms/prediction, stable 15–17 req/s, bounded memory

**Notes:** 60 s. This slide answers "is this real engineering?" — tests,
security, observability, and measured numbers.

---

## Slide 11 — Challenges & decisions

- **CPU-only inference** → thread pool + semaphore; throughput stable from
  10→50 concurrency, memory bounded (957 MB → 2.2 GB)
- **Small data** → transfer learning + aggressive regularization
- **Fine-grained classes** → calibration gate, top-3, explanation
- **Community data** → moderation + versioned datasets + registry with rollback
- **Honest trade-offs** → in-memory rate limits (Redis pattern shipped), sync
  retraining (queue on roadmap)

**Notes:** 60 s. Picks: mention the torch `+cpu` pip resolution bug and the
race-condition test that caught a real buffer bug — concrete, memorable.

---

## Slide 12 — The data flywheel

```
user submits photo → admin moderates → dataset version bumps
      → retrain → new model in registry → deploy (rollback-safe)
```

- Versioned datasets (`1.0.0 → 2.0.0` breed, `1.3.0` images)
- Model registry: stage, review, deploy — never overwrite the live model
- Automatic index/validation; startup model warmup

**Notes:** 45 s. This is the "product" slide — it shows MLOps thinking beyond
the notebook.

---

## Slide 13 — Results so far

| Metric | Value | Source |
|---|---|---|
| Val accuracy | 95.19% | training_metadata.json |
| Inference (CPU, c=10) | 553 ms avg / 674 ms p95 | stress report |
| Throughput | ~17 req/s (stable) | stress report |
| Tests | 357 + 40, gate ≥ 75% | CI |
| Docker context | ~62 MB, non-root | .dockerignore |

**Notes:** 45 s. Every number on this slide is in the repo — say so.

---

## Slide 14 — Future work

- ONNX export → 2–3× inference speedup
- Redis-backed rate limits + cache (multi-worker)
- Async retraining queue + dataset diffs
- 100+ breeds, object detection, mobile camera
- Automated model cards + calibration monitoring

**Notes:** 30 s. Shows trajectory, not just current state.

---

## Slide 15 — Conclusion & Q&A

- **What it is:** a complete, explainable, open ML platform
- **What it proves:** ML fundamentals, full-stack engineering, MLOps, security
- **What's next:** your question?

**Links:** GitHub · docs · live demo

**Notes:** 30 s. Then Q&A — have `docs/career/interview-prep.md` answers ready.

---

## Deck production tips

- Use the Mermaid diagrams from `docs/architecture-diagrams.md` (render to
  SVG/PNG via mermaid-cli for offline decks).
- Fonts: Inter/system; keep ≥ 24 pt body, ≥ 32 pt titles.
- One Grad-CAM before/after image on slide 8 is worth a thousand words.
- Timebox: practice once fully; 10–12 min + 5 min Q&A.
