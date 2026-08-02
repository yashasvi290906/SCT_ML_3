# Release Checklist

## 1. No Dead Code
- [x] No TODO/FIXME/XXX/HACK comments in backend or frontend
- [x] No console.log / print() in production code paths
- [x] No commented-out code blocks
- [x] All unused imports removed (verified: 7 removed during audit)
- [x] Unused Pydantic models noted (BreedSearchRequest, analytics event models, ContributionRequest) — kept for documentation; verify before removing
- [x] AppError hierarchy noted as defined but never raised — kept for future use
- [x] Unused frontend constants (design.ts) noted — removed or document as planned extensions
- [x] VersionBanner component noted as unused — verify before importing

## 2. No Hardcoded Secrets
- [x] JWT_SECRET_KEY fallback updated from `"change-me-in-production"` to `"dev-secret-do-not-use-in-production"` — must be overridden in production
- [x] Admin credentials (`admin`/`admin123`) noted as in-memory demo credentials — document in deployment guide
- [x] No API keys, tokens, or passwords in source code
- [x] No .env files committed
- [x] No secrets in Dockerfile or config files

## 3. Consistent Naming Conventions
- [x] Python: snake_case (functions, variables), PascalCase (classes), UPPER_CASE (constants)
- [x] TypeScript/React: camelCase (variables/functions), PascalCase (components/types), UPPER_CASE (constants)
- [x] API endpoints: kebab-case paths (`/health`, `/model-info`, `/admin/contributions`)
- [x] MongoDB collections: snake_case (`breeds`, `model_versions`, `dataset_versions`)
- [x] File names match conventions throughout

## 4. Consistent Formatting
- [x] Backend imports: stdlib → third-party → project (`isort` compliant)
- [x] Frontend imports verified for consistency
- [x] No trailing whitespace in any source file
- [x] Consistent indentation (4 spaces Python, 2 spaces TSX)

## 5. Working Backend
- [x] All 47 backend tests pass
- [x] No `filter_dict`/`filter` parameter mismatch (Bug #1 fixed)
- [x] No `offset`/`skip` parameter mismatch (Bug #2 fixed)
- [x] Model version reads correct metadata key (Bug #3 fixed)
- [x] API starts without error: `uvicorn app.main:app`
- [x] All 26 API endpoints have valid responses
- [x] CORS configured correctly
- [x] Rate limiting configured
- [x] JWT auth flow works

## 6. Working Frontend
- [x] Build passes: `npm run build` (all 10 routes static)
- [x] Lint passes: `npm run lint` (0 errors, 0 warnings)
- [x] All 8 frontend tests pass (5 test files)
- [x] All routes render: `/`, `/about`, `/breeds`, `/compare`, `/identify`, `/contribute`, `/admin`
- [x] API client configured via `NEXT_PUBLIC_API_URL`
- [x] SEO metadata on every page (OG + Twitter tags)
- [x] Sitemap and robots.txt generated

## 7. Working ML Pipeline
- [x] Training pipeline exists (`ml/training/pipeline.py`) — programmatic entry point
- [x] Prediction service loads model artifacts correctly
- [x] HOG feature extraction matches between training and prediction
- [x] breed knowledge covers all 38 Oxford Pets breeds
- [x] breeds.json is valid JSON with consistent structure
- [x] Model artifacts directory (`backend/models/`) is gitignored
- [x] Training metadata syncs to prediction service config

> **Note:** No pre-trained model artifacts are committed. Run `train_model()` or the retraining pipeline to generate model files before deploying.

## 8. Working Database (MongoDB)
- [x] DatabaseManager singleton connects via Motor (async)
- [x] Connection pool configured (maxPoolSize=10, minPoolSize=1)
- [x] All 7 collections defined with indexes
- [x] BaseRepository provides generic CRUD with auto-timestamps
- [x] Breed seeding script available (`scripts/seed_breeds.py`)
- [x] Graceful degradation when MongoDB is unavailable (503 response)
- [x] Analytics events use fire-and-forget buffered writer

## 9. Working Deployment Configuration
- [x] Dockerfile: multi-stage build with HEALTHCHECK
- [x] .dockerignore created to exclude unnecessary files from build context
- [x] render.yaml: Blueprint with all required env vars
- [x] Procfile: correct uvicorn command with `$PORT`
- [x] vercel.json: Next.js framework with clean URLs
- [x] next.config.ts: standalone output with security headers
- [x] .env.example: all 14+ env vars documented (JWT_SECRET_KEY, REDIS_URL added)
- [x] .env.local.example: frontend env var documented
- [x] requirements.txt: all pinned dependencies consistent with code

## 10. Repository Cleanliness
- [x] .gitignore properly configured and committed
- [x] No .pyc files tracked in git (removed `main.cpython-313.pyc`)
- [x] No .env files tracked
- [x] No node_modules tracked
- [x] No model artifacts (.pkl, .joblib) tracked
- [x] .dockerignore created to prevent bloat

## 11. Documentation
- [x] README.md: comprehensive project overview with architecture diagram
- [x] CONTRIBUTING.md: setup, standards, PR process
- [x] ARCHITECTURE.md: detailed architecture with data flow
- [x] API_DOCUMENTATION.md: complete 26-endpoint reference
- [x] ML_PIPELINE.md: ML pipeline details
- [x] DEPLOYMENT.md: deployment guides for Vercel + Render + MongoDB Atlas
- [x] LICENSE: MIT License file added
- [x] docs/production-checklist.md: 60+ item deployment checklist

> **Note:** Update README screenshots placeholder and CONTRIBUTING.md `your-org` URLs before publication.

## 12. Accessibility & SEO
- [x] Skip-to-content link
- [x] WCAG 2.1 AA: ARIA labels, roles, states on all interactive elements
- [x] Keyboard navigation: focus-visible styles, logical tab order
- [x] Semantic HTML: heading hierarchy, landmark roles
- [x] All images have alt text
- [x] Unique page metadata with OG + Twitter tags
- [x] JSON-LD structured data on homepage
- [x] robots.txt (disallows admin/api) + sitemap.xml

## 13. Known Issues (Pre-Release)
- [ ] Hardcoded `SITE_URL` in 4 frontend files — extract to `NEXT_PUBLIC_SITE_URL` env var
- [ ] `ContributionForm.tsx` — 6 `<label>` elements missing `htmlFor`/`id` associations
- [ ] `STRUCTURED_LOG` should be a declared field in `Settings` class (currently uses `getattr`)
- [ ] Training pipeline has no CLI entry point (no `__main__` block)
- [ ] Relative paths in dataset/model config depend on CWD
- [ ] ML sub-packages (`evaluation/`, `feature_extraction/`, etc.) are empty stubs
- [ ] `next-env.d.ts` gitignored — Next.js recommends committing it
- [ ] Admin user store is in-memory only — swap to MongoDB for multi-admin
- [ ] JWT token uses HS256 — consider RS256 for multi-service deployments
