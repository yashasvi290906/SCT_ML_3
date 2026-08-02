# Portfolio Website Content

Ready-to-paste sections for a personal portfolio page. Replace the bracketed
placeholders (`[github]`, `[demo]`, etc.) with real links.

---

## Project card

**PetInsight AI — Explainable Pet Breed Identification Platform**

> An open-source, production-shaped ML platform that identifies 37 dog and
> cat breeds from a photo — and shows you *why* with Grad-CAM explanations.
> FastAPI · PyTorch · Next.js 16 · MongoDB · Docker · CI/CD.

| Link | URL |
|---|---|
| GitHub | `[github]` |
| Live demo | `[demo]` |
| System design | `[github]/docs/system-design.md` |
| Architecture diagrams | `[github]/docs/architecture-diagrams.md` |
| API reference | `[github]/API_DOCUMENTATION.md` |
| Research draft | `[github]/docs/research/paper-draft.md` |

---

## Project summary (portfolio "about" paragraph)

PetInsight AI is an end-to-end machine learning platform: upload a photo of a
dog or cat, get a breed prediction with calibrated confidence, a Grad-CAM
visualization of what the model focused on, and a structured explanation in
plain language. Behind the UI is a complete product loop — community photo
submissions, an admin moderation queue, versioned datasets, and a retraining
pipeline — so the model improves with real contributions instead of sitting
static.

## Key achievements

- **95.2% validation accuracy** — EfficientNet-B0 with two-stage fine-tuning
  (label smoothing, MixUp/CutMix, EMA), trained on CPU only.
- **Dual-backend inference** — a fast HOG+SVM baseline and the CNN share one
  interface; the served model is a config flag.
- **Production hardening** — JWT auth, 4-tier rate limiting, magic-byte/SSRF
  upload validation, CSP/HSTS, Prometheus + OpenTelemetry, structured logs.
- **357 backend tests / 40 frontend tests** with a CI coverage gate ≥ 75%,
  lint, typecheck, Docker build, and dependency audits on every PR.
- **Measured performance** — ~550 ms average CPU inference (p95 674 ms),
  stable 15–17 req/s under load with bounded memory (saved baselines in repo).
- **Explainability built-in** — Grad-CAM / Grad-CAM++ / HiResCAM with
  structured textual explanations served with every prediction.

## Architecture highlights

- Async-first FastAPI + Motor (async MongoDB) with CPU-bound inference
  offloaded to a semaphore-guarded thread pool.
- Pluggable inference backends (HOG+SVM / EfficientNet-B0 / ONNX) behind one
  `InferencePredictor` interface.
- Community data flywheel: contribution → moderation → dataset version bump →
  retrain → model registry deploy with rollback.
- In-process TTL caching for analytics (30–60 s windows) with a documented
  Redis scaling path.

## Tech stack

`Python 3.13` · `FastAPI` · `PyTorch` · `scikit-learn` · `MongoDB (Motor)` ·
`Next.js 16` · `React 19` · `TypeScript` · `Tailwind CSS 4` · `Docker` ·
`GitHub Actions` · `Prometheus` · `OpenTelemetry`

## What I learned (bullets for an interview-friendly section)

- Fine-grained classification on small data: regularization matters more than
  architecture (label smoothing, MixUp/CutMix, EMA each visibly closed the
  generalization gap).
- Async frameworks don't remove the GIL — CPU-bound inference must be
  explicitly offloaded, and concurrency must be bounded or memory blows up
  under load.
- Explainability is a product feature, not a paper artifact: heatmaps need
  calibration, text, and a confidence gate to be trustworthy.
- Tests can be a design tool — race-condition tests surfaced real
  buffer/semaphore bugs that happy-path tests never would.

## Demo & screenshots

- [ ] Screenshot: landing page (`docs/assets/landing.png`)
- [ ] Screenshot: Grad-CAM result (`docs/assets/gradcam.png`)
- [ ] GIF: upload → prediction loop (`docs/assets/demo-loop.gif`)
- [ ] Video: 2–3 min walkthrough (`docs/assets/demo.mp4`)
