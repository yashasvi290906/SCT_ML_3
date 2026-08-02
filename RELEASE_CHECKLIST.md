# Release Checklist — PetInsight AI

Checklist for shipping the hardened PetInsight AI platform to production.
Items are grouped by gate; every box must be verified by a human before go-live.

## 1. Pre-flight (repository)

- [ ] `backend/` app code is committed (currently untracked in git).
- [ ] No secrets in git: run `git grep -iE "(secret|api[_-]?key|password)\s*=" -- `*.py` `*.ts` `*.tsx` `*.env*` and review hits.
- [ ] `.env` files are gitignored (`backend/.gitignore`, root `.gitignore`).
- [ ] `backend/.dockerignore` excludes `datasets/`, `reports/`, `.venv`, `_peek.py`; only `best_model.pth` ships in the image.

## 2. Automated gates (CI — `.github/workflows/ci.yml`)

- [ ] Backend: `pytest -q` passes (target ≥ 357 passed, 2 skipped locally; model/DB-dependent tests auto-skip in CI).
- [ ] Backend coverage gate (≥ 75%, configured in `pytest.ini`/`.coveragerc`) passes (currently 78.8%).
- [ ] Frontend: `npm run lint`, `npm run typecheck`, `npm test`, `npm run build` all green.
- [ ] Docker image builds (torch `+cpu` wheels resolve via the PyTorch CPU index in `Dockerfile`).

## 3. Security

- [ ] `AUTH_REQUIRED=true` and all of `ADMIN_USERNAME`, `ADMIN_PASSWORD`, `JWT_SECRET_KEY` set in production env.
  Generate secret: `python -c "import secrets; print(secrets.token_urlsafe(64))"`.
- [ ] `URL_FETCH_ALLOW_PRIVATE=false` (production default — SSRF guard active for `POST /predict/url`).
- [ ] `TRUSTED_HOSTS` set to the real API hostname (not `*`).
- [ ] `CORS_ORIGINS` set to the real frontend origin (e.g. `["https://petinsight.vercel.app"]`).
- [ ] `SECURITY_HEADERS_ENABLED=true`; HSTS is emitted automatically in `production`.
- [ ] `DOCS_URL` / `REDOC_URL` / `OPENAPI_URL` disabled (`null`) or restricted if docs must not be public.
- [ ] Cloudinary keys configured; contribution uploads verified end-to-end.
- [ ] Frontend CSP verified live in the browser (scripts/styles/images/fonts/API calls all load).

## 4. Hosting / infrastructure

- [ ] Backend host has ≥ 16 GB RAM for `SERVER_WORKERS=2` (torch inference + explain engine ≈ 2.2 GB per worker; local 7.7 GB host must run 1 worker).
- [ ] Proxy (Railway/Render/AWS ALB/Azure) passes `X-Forwarded-For`/`X-Forwarded-Proto` and host filtering; `--forwarded-allow-ips=*` is only safe behind such a proxy (see `render.yaml` note).
- [ ] MongoDB Atlas: allow-listed IPs / VPC peering, backup schedule, `MONGODB_URI` in secret manager.
- [ ] Health checks wired: `/api/v1/health` (liveness), `/api/v1/ready` (model readiness).
- [ ] Graceful shutdown drains in-flight requests (`--timeout-graceful-shutdown 30`).

## 5. Observability

- [ ] `/metrics` reachable (Prometheus or hosted scraper), `ENABLE_METRICS=true`.
- [ ] Structured JSON logging enabled (`STRUCTURED_LOG=true`) if shipping to a log aggregator.
- [ ] (Optional) OpenTelemetry: install `opentelemetry-sdk` + `opentelemetry-exporter-otlp`, set `OTEL_ENABLED=true` + `OTEL_EXPORTER_OTLP_ENDPOINT`.
- [ ] Uptime/error alerting on `error`-level logs, 5xx rate, and `ready` probe.

## 6. Performance (baselines from `backend/reports/stress_report.json`)

- [ ] Single predict p50 ≤ 100 ms on production instance class.
- [ ] 10 concurrent predicts p50 ≤ 600 ms, ≥ 15 req/s.
- [ ] RSS stable across a soak run (no growth; heap is bounded by the semaphore).
- [ ] Grad-CAM /explain latency acceptable (≈ 4 s @ 10 concurrent on dev host).

## 7. Content / frontend

- [ ] `frontend/.env.local` sets `NEXT_PUBLIC_API_BASE_URL` to the production API URL.
- [ ] OG/Twitter image (`/og-image.png`) renders in link previews.
- [ ] PWA manifest + apple web app metadata live.
- [ ] `robots.ts` and `sitemap.ts` point at the production domain.
- [ ] Manual smoke: identify, results, breeds, breed detail, compare, contribute, history, admin, API status.

## 8. Post-release

- [ ] `git tag v1.0.0` after merge; release notes from `PROJECT_AUDIT.md` + acceptance report.
- [ ] Update `CONTACT_EMAIL` in env.
- [ ] Re-run stress test on the production instance class and file a new report.

## 9. Code freeze & versioning

- [ ] Freeze: no feature merges to `main` after the release branch/tag is cut — only bug fixes (P0) until release.
- [ ] Version decided per SemVer (this release: `1.0.0`); bump in one place: `CHANGELOG.md` heading + backend `__version__`/`/version` response.
- [ ] `CHANGELOG.md`: move `[Unreleased]` items into the release section with PR references; link the compare view.
- [ ] Draft GitHub Release with release notes (summary, breaking changes, artifacts, migration steps if any).
- [ ] Create the tag only from a passing CI run (green check on the merged commit).

## 10. Documentation

- [ ] README badges/numbers match this release (test counts, coverage, model version).
- [ ] `API_DOCUMENTATION.md` reflects the shipped endpoints (no unreleased routes documented as live).
- [ ] `.env.example` contains every new variable introduced this cycle.
- [ ] `docs/` diagrams and system design match the shipped architecture.
- [ ] License/attribution notes updated for any new data or dependencies.

## 11. Backup

- [ ] MongoDB: snapshot + point-in-time recovery verified **before** deploy (not after an incident).
- [ ] Model checkpoints + `training_metadata.json` archived (S3/Cloudinary/Render disk) — they are the "source of truth" for rollback.
- [ ] `best_model.pth` (shipped image artifact) versioned against the release tag.
- [ ] Environment variables/secret values exported to a secret manager; a local copy in a password manager for emergency access.

## 12. Rollback plan

- [ ] Strategy: **config-driven model rollback** (deploy a previous `model_versions` entry — never delete the live checkpoint) and **release-tag rollback** for code.
- [ ] Documented runbook: (1) pause traffic or flip `MODEL_BACKEND` to the last-known-good version; (2) redeploy the previous image from the release tag; (3) verify `/startup-validation` + a canary prediction before reopening.
- [ ] DB rollback: restore from backup **only** if the release wrote schema-breaking data; otherwise leave data and roll forward.
- [ ] Rollback drill executed once in staging (timed, recorded).

## 13. Monitoring & alerting after go-live

- [ ] 1-hour post-release watch: error rate, 5xx, p95 latency, memory trend, model load success.
- [ ] Alerts: 5xx > 1% over 5 min; `ready` probe failing; error-level logs spike; coverage of `/metrics` scrape.
- [ ] Weekly review of analytics drift (popular breeds, unknown rate, latency) — the data flywheel's health signal.

## 14. Announcement materials

- [ ] Demo video + GIF (per `docs/screenshots-and-demo.md`) linked in the README.
- [ ] LinkedIn post (short/medium versions in `docs/career/linkedin.md`) drafted with live links.
- [ ] Screenshots captured into `docs/assets/`.
- [ ] One-paragraph "release notes" for Show HN / Reddit / community boards.
- [ ] Social preview image (`frontend/public/og-image.png`) verified on the live domain.

## 15. Final acceptance criteria

- [ ] All automated gates green on the release commit (tests, coverage ≥ 75%, lint, typecheck, build, docker).
- [ ] Security checklist (section 3) verified by a human on the **live** instance, not just locally.
- [ ] `/startup-validation` returns `pass` on the production instance.
- [ ] Full manual smoke of the critical path (identify → results → explain → contribute → admin approve → retrain) on the live environment.
- [ ] Demo instance reachable; screenshots + GIF captured from it.
- [ ] Rollback runbook reviewed by a second person.
- [ ] Release announced; repository public; Discussions enabled; good-first-issue labels applied.
