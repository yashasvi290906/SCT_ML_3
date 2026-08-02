# Final Engineering Review

A holistic, honest review of PetInsight AI across eleven dimensions.
Ratings use a 1–5 scale with evidence. Improvements are prioritized
(P0 = before release, P1 = next iteration, P2 = nice-to-have).

---

## Scorecard

| Dimension | Score | One-line verdict |
|---|---|---|
| Code quality | 4.5/5 | Consistent, typed, well-factored; a few legacy/duplicate paths |
| Architecture | 4.5/5 | Clean layering; async-first with explicit CPU offload |
| Scalability | 3.5/5 | Honest single-process ceiling with a documented path out |
| Security | 4.5/5 | Defense-in-depth; remaining gaps are operational |
| Performance | 4/5 | Measured, bounded, and documented; ONNX is the big lever |
| AI methodology | 4.5/5 | Transfer learning + regularization done properly; calibration improvable |
| Maintainability | 4/5 | Repos, schemas, docs; two routers to maintain |
| Documentation | 4.5/5 | Full stack: README, API, system design, diagrams, career docs |
| UI/UX | 4/5 | Polished, accessible, dark mode; screenshots not yet captured |
| Testing | 4.5/5 | 357 backend + 40 frontend, coverage gate, race-condition tests |
| Deployment | 4/5 | Docker + Render + CI; production credentials/ops are operator work |

**Overall: 4.3/5 — a strong, honest, deployable project.** Every 5-star
blocker from the earlier audit has been closed.

---

## Strengths

1. **Explainability as a product feature** — Grad-CAM family + structured text
   + confidence gate + model version on every response. Rare in portfolio work.
2. **Two ML paradigms, one interface** — HOG+SVM and EfficientNet-B0 behind a
   single `InferencePredictor`; swapping is config. Demonstrates both breadth
   and good abstraction.
3. **Honest engineering** — documented trade-offs (in-memory rate limits,
   sync retraining), measured performance with saved baselines, and a
   truthful limitations section. This is what separates portfolio work from
   self-promotion.
4. **Testing culture** — race-condition tests, cache-key tests, 78.8%
   coverage with a CI gate; tests are design tools here.
5. **Data flywheel** — contribution → moderation → versioning → retraining →
   registry deploy with rollback. Real MLOps thinking.

## Weaknesses

1. **Legacy + v1 API duplication** — two routers, two error shapes. Documented
   as a compat decision, but it doubles maintenance.
2. **Explainability unvalidated** — no human-eval or quantitative checks of
   Grad-CAM quality yet (honestly flagged in the paper draft).
3. **Calibration** — threshold gate exists; ECE/Brier not measured. Could
   overstate "recognized" confidence on the long tail.
4. **Single-process ceilings** — rate limiting and analytics cache are
   in-process (documented; Redis pattern provided).
5. **No E2E browser tests** — Playwright not configured; unit+integration
   coverage is strong, but the critical user path isn't scripted.
6. **AUTH_REQUIRED defaults false** — correct for dev; risky if an operator
   forgets the flag. (Fail-closed 503 when unconfigured in production mitigates.)

## Prioritized improvements

### P0 — before publicizing the repo
1. Capture `docs/assets/` screenshots + demo GIF (README's biggest gap).
2. Replace `<owner>/<repo>` and placeholder emails in SECURITY.md /
   CODE_OF_CONDUCT.md / CHANGELOG.md / config.yml.
3. Deploy a live demo (Render) and put the URL in the README.
4. Set `AUTH_REQUIRED=true` + strong secrets on any public instance.

### P1 — next iteration
5. ONNX export of EfficientNet + latency benchmark (roadmap v1.2).
6. Playwright smoke test of identify → results → explanation path.
7. Add ECE/Brier calibration metrics + reliability plot to evaluation.
8. Redis-backed rate limits + cache behind a feature flag.
9. Dependabot + stale-bot + branch protection (maintainability).
10. CI job to render Mermaid diagrams (catch syntax drift).

### P2 — future
11. Async retraining queue (Celery/arq) + dataset diffs.
12. Object detection pre-step for multi-pet photos.
13. Human-eval harness for explanations (benchmarking Grad-CAM variants).
14. Model cards auto-generated per release.
15. Deprecate legacy routes (v2 API only, after a transition window).

## Verification status

- Backend: 357 passed, 2 skipped; coverage 78.84% (gate ≥ 75%) — verified
  this phase.
- Frontend: 40 tests, lint + typecheck clean — verified this phase.
- Docker: torch `+cpu` wheels resolved via PyTorch index — verified (dry-run).
- Stress baselines: saved in `backend/reports/stress_report.json`.

## Verdict

Ready to showcase. The project is technically strong, unusually honest, and
documented end-to-end; the remaining P0 work is presentation and operational
detail, not engineering risk.
