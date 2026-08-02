# Open-Source Readiness Evaluation

An honest assessment of how ready this repository is for external
contributors, with concrete recommendations. Ratings: **Ready** ·
**Almost** · **Needs work**.

---

## 1. Governance

| Item | Status | Notes |
|---|---|---|
| LICENSE (MIT) | ✅ Ready | Root `LICENSE`, referenced everywhere |
| CONTRIBUTING.md | ✅ Ready | Setup, test commands, style, PR process |
| CODE_OF_CONDUCT | ✅ Ready | Contributor Covenant 2.1 |
| SECURITY.md | ✅ Ready | Private reporting + coordinated disclosure |
| Issue templates (bug/feature) | ✅ Ready | YAML forms with labels + components |
| PR template | ✅ Ready | Tests, changelog, docs checklist |
| Label set | ✅ Ready | `.github/labels.yml` — apply via label-sync action |
| Discussions | 🟡 Almost | `config.yml` references it; enable the feature + add categories (Q&A, Show & Tell, Ideas) |
| Changelog | ✅ Ready | `CHANGELOG.md` (Keep a Changelog) |
| Maintainers file | 🟡 Almost | Add `MAINTAINERS.md` with review expectations |

## 2. Repo hygiene

| Item | Status | Notes |
|---|---|---|
| No secrets committed | ✅ Ready | Grep-scan clean; `.env.example` only |
| `.gitignore` coverage | ✅ Ready | Root + backend + frontend; model/dataset artifacts excluded |
| Small, meaningful file names | ✅ Ready | Flat, consistent layout |
| Build context hygiene | ✅ Ready | ~62 MB Docker context |
| Branch protection | 🟡 Almost | Enable on `main`: require CI checks + 1 review + linear history |
| Auto-close stale PRs | 🟡 Almost | `actions/stale` (60 days) |
| Dependabot | 🟡 Almost | Add config for pip + npm (security updates) |

## 3. Contribution workflow

**Ready:** CI runs on every PR (4 jobs), tests are fast (~30 s backend),
coverage gate enforces quality, and the PR template captures the required
evidence.

**Recommendations:**

1. **Add a `DEVELOPMENT.md`** — quickstart in 2 minutes (vs CONTRIBUTING's
   deeper guide): clone → env → backend → frontend → first PR. External
   contributors are used to a single canonical quickstart.
2. **Label good first issues.** Suggestions below.
3. **Publish a roadmap issue pin** with milestones so contributors can self-select.

## 4. Good-first-issue candidates (concrete, verifiable)

| Suggested issue | Difficulty | Value |
|---|---|---|
| Add unit tests for `app/config/validation.py` (currently ~26% covered) | Easy | Raises gate coverage |
| Unit tests for `app/services/retraining.py` (dry-run paths with fakes) | Medium | Core business logic |
| `npm audit` cleanup in frontend dev deps | Easy | Security posture |
| ONNX export script for EfficientNet + latency table update | Medium | Roadmap v1.2 seed |
| `docs/assets/` — capture screenshots per `docs/screenshots-and-demo.md` | Easy (non-code) | README quality |
| Replace `[PLACEHOLDER]` sections in `docs/research/paper-draft.md` with real experiments | Medium (research) | Academic value |
| Add `actions/stale` + Dependabot configs | Easy | Maintainer tooling |
| CI: cache ONNX/torch wheels to speed up docker job | Medium | CI speed |

## 5. Documentation gaps (to close before marketing the repo)

- [ ] `MAINTAINERS.md` (review expectations, release process)
- [ ] `DEVELOPMENT.md` (2-minute quickstart)
- [ ] Dependabot + stale-bot configs
- [ ] GitHub Discussions categories + welcome post
- [ ] `docs/assets/` screenshots + demo GIF (biggest README win)
- [ ] Replace `<owner>/<repo>` placeholders in SECURITY.md, CODE_OF_CONDUCT.md,
      CHANGELOG.md, `.github/ISSUE_TEMPLATE/config.yml`
- [ ] Replace placeholder contact emails (`security@petinsight.dev`, etc.)
- [ ] Live demo URL in README once deployed

## 6. Coding standards & review culture

- **Python**: ruff + pyright expectations documented in CONTRIBUTING; tests
  are the contract (357 today).
- **TypeScript**: ESLint + `tsc --noEmit` gated in CI.
- **Commit style**: keep conventional-ish, PR-scoped; linear history once
  branch protection is on.
- **Reviews**: require 1 maintainer approval; contributors get feedback within
  48 h (set expectations in MAINTAINERS.md).

## 7. Verdict

**Core contributor-readiness: Ready** — governance, CI, templates, and docs
are in place. The remaining work is *operational* (bots, branch protection,
placeholders) and *marketing* (screenshots, demo, discussions). Estimate:
**2–4 hours** to close everything on this list.
