# Acceptance Report — PetInsight AI Hardening Project

**Status:** All planned work complete. Full test suites green (backend 357 passed / 2 skipped; frontend 40 passed). Coverage gate ≥ 75% met (78.8%). No known open blockers.

## 1. Security

| Control | Result |
|---|---|
| SSRF guard (private/loopback/link-local/CGNAT/metadata/reserved ranges; DNS + every redirect hop) | ✅ `app/services/api/prediction.py` `_validate_url_host`; disabled in prod via `URL_FETCH_ALLOW_PRIVATE=false` |
| Zip-bomb defense (ratio ≤ 200x, per-member + total caps, streaming reads) | ✅ zip members reduced to `BatchFile(contents=b"")` |
| Upload validation (magic bytes + extension + content, size caps, polyglot rejection) | ✅ (pre-existing, verified) |
| Auth: env credentials, timing-safe compare, JWT (iss/aud/jti/nbf), prod fail-closed | ✅ `app/core/auth.py`; config-gated `AUTH_REQUIRED` |
| Admin mutation gate + per-endpoint rate limits (30 predict / 20 upload / 60 admin / 10 auth per min) | ✅ |
| X-Forwarded-For validation (peer-trusted unless localhost proxy) | ✅ `_client_key` in `app/core/dependencies.py` |
| Security headers (CSP, frame-ancestors, nosniff, HSTS in prod) | ✅ backend middleware + frontend `next.config.ts` headers() |
| Zip traversal, empty/missing content, oversized-file paths | ✅ covered by `tests/test_hardening_security.py` |

## 2. Reliability & races

| Item | Result |
|---|---|
| Singleton prediction service (no per-request model reload) | ✅ legacy `_get_service()` now returns a process-wide singleton |
| Explainability engine race (concurrent Grad-CAM) | ✅ `threading.Lock` + per-method engine cache |
| `model_version` / class labels / metadata disk reads | ✅ cached via `InferenceCache` |
| Analytics aggregations (6–8 per dashboard load) | ✅ new `TTLCache` (`app/core/cache.py`), 30–60 s TTL, automatic expiry; 8 new tests |
| Redirect-hook crash in URL fetching | ✅ hook now receives `httpx.Request` |
| Bounded pagination (`/breeds/search` ≤ 100, admin ≤ 100) | ✅ FastAPI `Query(ge=1, le=100)` |

## 3. Performance (dev host: 8 cores / 7.7 GB RAM, 1 worker)

| Scenario | Pre-fix | Post-fix |
|---|---|---|
| 10 concurrent predicts (avg latency) | 985 ms | **553 ms** (~44% better) |
| 50 concurrent predicts (avg latency) | ~7 s; batch x25 timed out | **3.04 s**; batch x25 completes |
| 50 concurrent throughput | — | **15–17 req/s** |
| RSS | unstable under load | stable 617 MB → 2.2 GB (with explain engine), no growth |

Mechanism: `INFERENCE_MAX_CONCURRENCY` semaphore (default half cores) + `TORCH_NUM_THREADS` (half cores) eliminate intra-op thread oversubscription; `weights_only=True` on checkpoint load.

## 4. Docker / deployment

- Multi-stage `python:3.13-slim`, non-root `appuser`, HEALTHCHECK, graceful shutdown, `PYTHONUNBUFFERED=1`.
- `.dockerignore` shrinks build context ~1.5 GB → ~62 MB (ships only `best_model.pth`).
- **Fixed**: Docker build now resolves `torch==2.13.0+cpu` via `--extra-index-url https://download.pytorch.org/whl/cpu` (PyPI alone fails).
- `render.yaml`/`Procfile` pass `--forwarded-allow-ips=*` behind proxy (rate limits see real client IPs).

## 5. CI/CD

- `.github/workflows/ci.yml`: backend tests + coverage gate (≥75%, configured via `pytest.ini`/`.coveragerc`), frontend lint/typecheck/test/build, Docker image build (cached via GHA), plus a new advisory `security-scan` job (`pip-audit` + `npm audit`, non-gating).
- New `typecheck` script (`tsc --noEmit`) in `frontend/package.json`; `requirements-dev.txt` added.

## 6. Observability

- Prometheus `/metrics` (own registry: request count/duration, predictions, errors, inference duration, model info) — pre-existing, verified wired at root + `/api/v1/system/metrics`.
- **New**: optional OpenTelemetry hooks (`app/telemetry.py`) — `OTEL_ENABLED` + OTLP endpoint; HTTP spans from `MetricsMiddleware`; no-op when SDK absent (4 new tests).
- Structured JSON logging pre-existing.

## 7. Frontend polish

- OG/Twitter card image generated (`public/og-image.png`, 1200×630).
- PWA `manifest.webmanifest` + apple web app metadata + `metadataBase` images.
- Security headers + CSP in `next.config.ts` (connect-src includes API base from env).
- Compare page: swallowed API errors now surface via toast.
- Admin ReviewModal: Escape-to-close, backdrop click close, focus-visible rings, `"use client"`.
- Contrast: breed hero watermark `text-primary/45 → /60`, breed card `40 → /55` (decorative elements kept AA-safe).
- Mojibake scan: clean.

## 8. Test inventory (delta since audit baseline)

| Suite | Count | Status |
|---|---|---|
| `tests/test_hardening_security.py` (new) | 25 | ✅ |
| `tests/test_hardening_auth.py` (new) | 13 | ✅ |
| `tests/test_cache.py` (new) | 8 | ✅ |
| `tests/test_telemetry.py` (new) | 4 | ✅ |
| `tests/test_services_coverage.py` (new) | 39 | ✅ |
| Full backend suite | **357 passed, 2 skipped** | ✅ |
| Coverage gate (API/service surface, per `.coveragerc`) | **78.8%** (≥75% required) | ✅ |
| Frontend (vitest) | 40 passed | ✅ |
| Frontend typecheck / lint | clean | ✅ |

## 9. Known limitations (accepted, documented)

1. `AUTH_REQUIRED` defaults **false** — frontend admin UI has no login flow yet; flip on once credentials are set (release checklist step 3).
2. Rate limiting is in-memory → per-process. Correct for 1–2 workers; move to Redis (pattern in `app/core/redis_rate_limit.py`) when scaling horizontally.
3. Analytics TTL cache is in-process; multi-process deployments get up to N×(TTL) staleness window (30–60 s).
4. 2 workers require ≥ 16 GB host; the local 7.7 GB machine must run 1 worker.
5. `render.yaml` still has placeholder values (`CORS_ORIGINS`, `TRUSTED_HOSTS`) for the operator to fill.

## 10. Sign-off

- [ ] Backend suite green (357 passed / 2 skipped), coverage gate ≥ 75%
- [ ] Frontend suite green (40 passed), typecheck + lint clean
- [ ] Docker image builds locally/CI
- [ ] Release checklist completed for the target environment
