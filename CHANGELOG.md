# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial open-source release of PetInsight AI.
- `SECURITY.md`, `CODE_OF_CONDUCT.md`, issue/PR templates, and label set
  for contributor onboarding.
- Full documentation suite: system design, architecture diagrams,
  screenshots/demo guide, career showcase docs, research paper draft
  structure, and presentation deck content.
- CI coverage gate (>= 75%) driven by `pytest.ini` / `.coveragerc`, plus an
  advisory dependency security-scan job (`pip-audit` + `npm audit`).

### Changed
- README rewritten for a public showcase audience (badges, architecture
  diagrams, API examples, performance tables).
- Coverage policy: the CI gate measures the API/service surface; training-side
  packages (`app/dataset/`, `app/features/`, `app/models/`) are exercised by
  the training CLI.

## [0.1.0] - 2026-08-02

First functional release (pre-open-source). Features:

- Breed identification via HOG + SVM (fast, CPU-friendly) with an
  EfficientNet-B0 two-stage fine-tuned variant (val accuracy 0.952).
- Grad-CAM explainability with structured textual explanations.
- 38-breed knowledge base with care, health, grooming, and temperament data.
- Community contribution workflow: submit, moderate, approve, retrain.
- Admin API with JWT auth, rate limiting, analytics dashboard, and
  Prometheus + OpenTelemetry observability.
- Next.js 16 frontend (App Router, React 19, dark mode, responsive).
- Docker multi-stage image, Render config, GitHub Actions CI/CD.

[Unreleased]: https://github.com/<owner>/<repo>/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/<owner>/<repo>/releases/tag/v0.1.0
