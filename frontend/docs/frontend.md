# PetInsight AI — Frontend

The web frontend for the PetInsight AI pet breed classification platform. Built on Next.js (App Router) with React 19, TypeScript, Tailwind CSS v4 and Framer Motion, it talks to the FastAPI backend (see `docs/backend.md`) through a typed v1 REST client.

## Stack

| Concern       | Technology                                                       |
| ------------- | ---------------------------------------------------------------- |
| Framework     | Next.js 16 (App Router, Turbopack)                               |
| UI            | React 19 + TypeScript (strict)                                   |
| Styling       | Tailwind CSS v4 (`@tailwindcss/postcss`) + `tw-animate-css`      |
| Components    | Radix primitives (via `radix-ui`) + shadcn/ui patterns           |
| Animations    | Framer Motion 12 + CSS keyframes                                 |
| Data fetching | TanStack React Query 5 (axios client)                            |
| Forms         | React Hook Form + Zod                                            |
| Theme         | `next-themes` (class strategy, light / dark / system)            |
| Icons         | lucide-react                                                     |
| Notifications | sonner                                                           |
| Tests         | Vitest 4 + Testing Library (jsdom)                               |
| Analytics     | Internal provider registry (GA / Clarity / PostHog, opt-in)      |

## Folder structure

```
frontend/
├─ app/                        # Routes (App Router)
│  ├─ layout.tsx               # Providers, Toaster, fonts, skip-link, JsonLd
│  ├─ page.tsx                 # Landing: Hero → Features → Examples → How it works → Performance → Stack → Dataset → FAQ → CTA
│  ├─ identify/                # Upload + predict workflow
│  ├─ results/                 # Single prediction + explainability
│  ├─ breeds/ + breeds/[name]/ # Breed directory + profile page
│  ├─ history/                 # Saved predictions (localStorage)
│  ├─ api-status/              # Live backend health dashboard
│  ├─ settings/                # User preferences (RHF + Zod)
│  ├─ about/ · compare/ · contribute/ · admin/
│  ├─ not-found.tsx · error.tsx · sitemap.ts · robots.ts
├─ components/
│  ├─ ui/                      # Design-system primitives (button, card, badge, …)
│  ├─ common/                  # Cross-feature bits (ErrorState, ThemeToggle, StatusBadge, …)
│  ├─ layout/                  # Navbar, Footer
│  ├─ sections/                # Landing sections (Hero, Features, FAQ, …)
│  └─ features/                # Feature modules: upload, predict, explain, results, history, breeds, settings, status
├─ hooks/                      # usePredict, useBreeds, useModelInfo, useSettings, useHistory, useHealth
├─ services/
│  ├─ api/client.ts            # axios instance: retries, timeout, cancellation, error codes
│  └─ endpoints/               # typed v1 service functions (prediction, metadata)
├─ lib/                        # utils, image validation, analytics, motion variants, session bridge
├─ constants/                  # content.ts (copy/links), explain.ts (methods/colormaps)
├─ types/v1.ts                 # exact backend v1 response/request shapes
├─ public/examples/            # real dataset photos for the landing page
└─ __tests__/                  # Vitest suites (components, services, lib)
```

## Component hierarchy

```
app/layout.tsx
└─ AppProviders (Theme / Query / Settings / History)
   └─ Navbar · Footer
      └─ <Page>
         ├─ PredictWorkflow (identify)     → UploadZone → usePredict → results / inline batch
         ├─ ResultsClient (results)        → PredictionCard + BreedInfoCard + ExplainPanel
         ├─ BreedExplorer / BreedHero      → useBreeds → BreedCard grid
         ├─ HistoryList                    → HistoryCard list (search/filter/export/clear)
         ├─ StatusPage                     → useQuery polls (ready/live/model/config/version/latency)
         └─ SettingsForm                   → RHF + Zod → useSettings
```

Feature components consume the primitives in `components/ui` only — no direct DOM styling outside them.

## State management

| State        | Location            | Persistence        |
| ------------ | ------------------- | ------------------ |
| Server data  | React Query         | In-memory cache (staleTime 30s, gcTime 10m, retry 2) |
| Preferences  | `useSettings`       | localStorage `petinsight.settings` |
| History      | `useHistory`        | localStorage `petinsight.history` (max 50, downscaled 320px JPEG thumbnails) |
| Prediction flow | `PredictWorkflow` | None — navigates to `/results?id=<entryId>` |

Single-image flow: predict → `useRecordPrediction` stores the entry → redirect to `/results?id=…`. If history is disabled, the result is bridged via `sessionStorage` (`lib/current-result.ts`) and `/results` falls back to the image + result without saving. Multi-file flow: batch prediction is rendered inline on `/identify` with CSV export — no navigation.

## API layer

- `services/api/client.ts` — axios instance: base URL `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`), 30s timeout, 2 retries with exponential backoff on idempotent 5xx/429, request cancellation, bearer-token injection. Errors are normalized into `ApiError { code, status, data, message }` with codes like `network`, `timeout`, `model_unavailable`, `rate_limited`.
- `services/endpoints/*.ts` — typed functions for every v1 endpoint (predict, explain, batch, breeds, model-info, config, version, live, ready, health). Request/response types mirror the backend exactly in `types/v1.ts`.
- `ErrorState` maps `ApiError.code` to friendly copy and retry actions, so feature code never renders raw errors.

## Design system

- **Tokens** (`app/globals.css`): OKLCH semantic palette — deep emerald primary, warm gold accent, slate neutrals; `:root` light + `.dark` theme; `@theme inline` maps tokens to Tailwind utilities (`bg-card`, `text-muted-foreground`, `border-primary/40`, …) and exposes `--color-pet` / `--color-gold` brand aliases.
- **Layout utilities**: `content-container` (max-w-3xl), `wide-container` (max-w-7xl), `glass` (blur + translucency for nav/hero).
- **Primitives** (`components/ui`): button (ripple on click), card, badge, input, label, slider, dialog, tooltip, skeleton, progress (with indeterminate state).
- **Typography**: Geist Sans (`--font-sans`) and Geist Mono (`--font-mono`) loaded as CSS variables.

## Animation map

| Where            | Motion                                             | Respects reduced-motion |
| ---------------- | -------------------------------------------------- | ----------------------- |
| Landing sections | `fadeUp` / `staggerContainer` on viewport mount     | global CSS toggle + Framer `useReducedMotion` |
| Hero             | Floating glass cards (`float-slow`), grid background, gradient blobs | CSS media query |
| Buttons          | Ripple on pointer-down                              | – |
| Confidence meter | Count-up label + SVG arc (900ms ease-out)           | jumps to final value |
| Explain panel    | View fades, split slider, zoom transitions          | – |
| Upload previews  | `AnimatePresence` layout enter/exit                 | – |
| FAQ              | Height collapse via `AnimatePresence`               | – |
| Status badge     | Infinite pulse when online                          | – |

Variant presets live in `lib/motion.ts`; global `prefers-reduced-motion` handling in `globals.css`.

## Responsive strategy

- Mobile-first utility classes at every breakpoint (`sm`/`md`/`lg`).
- Navbar collapses to a hamburger menu below `md`; footer stacks columns below `lg`.
- Predict/results grids stack on mobile; the results image panel becomes sticky on `lg`.
- Explain panel viewport is scrollable (`max-h-[560px] overflow-auto`) with zoom levels 1×–3×.
- Dialog content scrolls on short screens (`max-h-[90dvh]`).

## Accessibility

- Skip link to `#main-content`; visible `:focus-visible` rings everywhere.
- Semantic landmarks: `header`/`nav`/`main`/`footer`, `aria-label` on navs and icon buttons, `aria-current="page"` on active links.
- Confidence meter uses `role="meter"` + `aria-valuenow`; FAQ uses native buttons with `aria-expanded` / `aria-controls`.
- Form fields have associated `<label>`s; validation errors are announced (`role="alert"`).
- Color contrast checked against the semantic tokens; success/warning/destructive variants carry icons, not colour alone.
- Full keyboard support: all interactive elements are real buttons/links or Radix primitives.

## Performance

- All landing sections below the Hero are `next/dynamic` with Suspense fallbacks (code-split, faster LCP).
- Static routes prerendered at build time (`sitemap.xml` covers all public pages).
- History thumbnails are downscaled to 320px JPEG before hitting localStorage; explain images are base64 data URLs rendered with plain `<img>` (client-only, no optimizer overhead).
- Query polling on `/api-status` is 30s and stops naturally with the page (React Query refetchInterval).
- Analytics providers load only when their env key is present, and failures are swallowed so tracking never breaks the app.

## Environment variables

| Variable                     | Purpose                                    |
| ---------------------------- | ------------------------------------------ |
| `NEXT_PUBLIC_API_URL`        | Backend base URL (default localhost:8000)  |
| `NEXT_PUBLIC_GA_MEASUREMENT_ID` | Opt-in Google Analytics (gtag)          |
| `NEXT_PUBLIC_CLARITY_PROJECT_ID` | Opt-in Microsoft Clarity               |
| `NEXT_PUBLIC_POSTHOG_KEY`    | Opt-in PostHog (script-based loader)       |
| `NEXT_PUBLIC_POSTHOG_HOST`   | PostHog ingest host override               |

## Commands

```bash
npm run dev        # development server
npm run build      # production build (typecheck + prerender)
npm run lint       # ESLint
npm test           # Vitest suites (40 tests)
```

## Testing

`__tests__/` covers: the Button Slot (asChild) contract, confidence meter accessibility + animation, ErrorState copy mapping, StatusBadge states, UploadZone validation flow (type/size/empty/dimension guards, max-file cap, remove), HistoryList (render, empty state, search, recognition filter, clear-with-confirm), `lib/utils`, plus the pre-existing service suites. `__tests__/setup.ts` provides the jsdom shims (matchMedia, ResizeObserver, Image decode) needed by Radix, Framer Motion and the image validator.
