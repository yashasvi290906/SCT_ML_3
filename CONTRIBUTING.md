# Contributing to PetInsight AI

First off, thank you for considering contributing! We welcome contributions from everyone — whether you're fixing a bug, adding a breed to the knowledge base, training a better model, or improving the documentation.

---

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Development Setup](#development-setup)
- [Project Structure](#project-structure)
- [Coding Standards](#coding-standards)
- [Testing](#testing)
- [Pull Request Process](#pull-request-process)
- [Adding Breeds to the Knowledge Base](#adding-breeds-to-the-knowledge-base)
- [Training a Model](#training-a-model)
- [Reporting Issues](#reporting-issues)

---

## Code of Conduct

We are committed to fostering a welcoming and inclusive community. Be respectful, constructive, and collaborative. Harassment, discrimination, or offensive behaviour will not be tolerated.

---

## Development Setup

### Prerequisites

- Python 3.13+
- Node.js 20+
- npm 10+
- Git

### Clone and Install

```bash
git clone https://github.com/your-org/petinsight.git
cd petinsight

# Backend
cd backend
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your settings

# Frontend
cd ../frontend
npm install
cp .env.local.example .env.local
# Edit .env.local with your settings
```

### Start Development

```bash
# Terminal 1 — Backend
cd backend
uvicorn app.main:app --reload --port 8000

# Terminal 2 — Frontend
cd frontend
npm run dev
```

### Verify

```bash
curl http://localhost:8000/health
# → {"status":"healthy"}

open http://localhost:3000
```

---

## Project Structure

```
petinsight/
├── backend/
│   ├── app/
│   │   ├── api/            # REST endpoint modules
│   │   ├── core/            # Config, security, logging, exceptions
│   │   ├── database/        # MongoDB connection, repositories
│   │   ├── features/        # HOG feature extraction
│   │   ├── middleware/      # Logging, rate limiting
│   │   ├── schemas/         # Pydantic request/response models
│   │   ├── services/        # Business logic services
│   │   ├── config/          # Dataset configuration, validation
│   │   └── main.py          # FastAPI app entry point
│   ├── datasets/            # Training datasets
│   ├── knowledge/           # Breed knowledge JSON
│   ├── ml/                  # Training pipeline
│   └── models/              # Trained model artifacts
├── frontend/
│   ├── app/                 # Next.js App Router pages
│   ├── components/          # React components (by domain)
│   ├── services/            # API client and endpoint modules
│   ├── types/               # TypeScript interfaces
│   ├── hooks/               # Custom React hooks
│   └── constants/           # App constants
└── docs/                    # Additional documentation
```

---

## Coding Standards

### Python (Backend)

- **Python 3.13+** — use modern typing (`list[str]`, `dict[str, Any]`, `| None`)
- **Formatting** — follow PEP 8 (we recommend `ruff` for linting)
- **Imports** — standard library → third-party → local (separated by blank line)
- **Type hints** — required for all function signatures
- **Docstrings** — NumPy-style docstrings for public APIs
- **No hardcoded values** — use `app.core.config.Settings` for configuration
- **No `print()`** — use the structured logging module (`app.core.logging`)
- **Async first** — use `async def` for I/O-bound endpoints and services
- **Pydantic schemas** — all request/response models must inherit from `BaseModel`
- **Dependency injection** — use FastAPI `Depends` for database access, not global state

### TypeScript / React (Frontend)

- **TypeScript** — strict mode enabled; avoid `any` where possible
- **ESLint** — run `npm run lint` before committing
- **Components** — functional components only; use hooks for state
- **Memoization** — wrap pure components with `React.memo`; use `useCallback`/`useMemo` for handlers and derived values
- **Dynamic imports** — use `next/dynamic` with `loading` fallbacks for heavy components
- **Tailwind CSS** — use utility classes; avoid custom CSS unless necessary
- **Accessibility** — all interactive elements must have visible focus states, ARIA labels, and semantic HTML
- **API client** — use the pre-configured Axios singleton in `services/api/client.ts`

### Git

- **Branch naming**: `feature/description`, `fix/description`, `docs/description`
- **Commit messages**: concise present tense — "Add breed comparison endpoint" not "Added breed comparison endpoint"
- **No secrets**: never commit `.env` files, API keys, or credentials

---

## Testing

### Backend Tests

```bash
cd backend
pip install -r requirements.txt -r requirements-dev.txt
pytest -v
```

We aim for >80% code coverage (CI gate: ≥ 75%, configured in `pytest.ini`/`.coveragerc`; the gate measures the API/service surface — training-side packages `app/dataset/`, `app/features/`, `app/models/` are exercised by the training pipeline CLI instead). Tests should cover:

- All REST endpoints (using FastAPI `TestClient`)
- Prediction service (mock HOG/SVM)
- Database repository operations (using mongomock or real test DB)
- Security validation (magic bytes, file size, MIME checks, SSRF guard, zip-bomb limits)
- Error handling (malformed input, missing data, auth failures)
- Auth flows (login, admin gate, JWT claims, unconfigured production → 503)
- Caching (`tests/test_cache.py`) and telemetry hooks (`tests/test_telemetry.py`)

> Model-dependent tests skip automatically when no checkpoint is present;
> DB-backed analytics tests assert `200 | 503` so the suite runs without
> MongoDB and without model weights (as in CI).

### Frontend Tests

```bash
cd frontend
npm run test           # Unit + integration tests (vitest)
npm run typecheck      # tsc --noEmit (required before push)
npm run test:e2e       # Playwright E2E tests (if configured)
```

- Component tests using React Testing Library
- API service layer tests with mocked Axios
- Accessibility tests (jest-axe)

### Linting

```bash
# Backend
cd backend
ruff check app/

# Frontend
cd frontend
npm run lint
npm run typecheck
```

### CI

GitHub Actions (`.github/workflows/ci.yml`) runs backend tests with coverage,
frontend lint/typecheck/tests/build, and a Docker image build on every push
to `main` and on PRs. The workflow must be green before merging.

---

## Pull Request Process

1. **Fork** the repository and create your branch from `main`
2. **Write tests** for new functionality or bug fixes
3. **Run linting** and ensure no violations
4. **Update documentation** — if you add an endpoint, update `API_DOCUMENTATION.md`; if you change the architecture, update `ARCHITECTURE.md`
5. **Open a pull request** with a clear title and description
6. **Link related issues** in the PR description (e.g., "Closes #42")
7. **Wait for review** — maintainers will review within 3 business days
8. **Address feedback** — make requested changes and push to the same branch

### PR Checklist

- [ ] Code follows the project's coding standards
- [ ] Tests added / updated
- [ ] All tests pass
- [ ] Linting passes (`ruff`, `eslint`) and frontend `typecheck` is clean
- [ ] Documentation updated (README, API docs, architecture)
- [ ] No `.env` files, secrets, or credentials committed
- [ ] Branch is up to date with `main`

---

## Adding Breeds to the Knowledge Base

The breed knowledge base is stored in `backend/knowledge/breeds.json`. Each breed is an object with 22 fields:

```json
{
  "name": "Golden Retriever",
  "species": "dog",
  "origin": "Scotland",
  "country": "United Kingdom",
  "lifespan": "10–12 years",
  "weight": "55–75 lbs",
  "height": "21–24 inches",
  "coat_type": "Medium, dense double coat",
  "temperament": "Intelligent, friendly, devoted",
  "energy_level": "High",
  "trainability": "High",
  "exercise_needs": "60+ minutes daily",
  "grooming_needs": "Moderate — brush 2–3 times weekly",
  "health_issues": "Hip dysplasia, elbow dysplasia, certain cancers",
  "diet": "High-quality large-breed formula",
  "climate_suitability": "Temperate",
  "apartment_friendly": false,
  "good_with_children": true,
  "good_with_other_pets": true,
  "interesting_facts": "One of the most popular dog breeds in the United States.",
  "similar_breeds": ["Labrador Retriever", "Flat-Coated Retriever"]
}
```

To add a breed, append a new object to the array and submit a pull request.

---

## Training a Model

```bash
cd backend
python -m ml.training.pipeline
```

This will:
1. Load images from `datasets/train/`
2. Extract HOG features
3. Train a linear SVM
4. Save the model to `models/`

To integrate with the API, ensure the model files exist at `backend/models/model.pkl`.

---

## Reporting Issues

- **Bug reports**: include steps to reproduce, expected vs actual behaviour, environment details, and logs
- **Feature requests**: describe the use case and proposed implementation
- **Security vulnerabilities**: email the maintainers directly — do not open a public issue

Use the [GitHub issue tracker](https://github.com/your-org/petinsight/issues) to report issues.
