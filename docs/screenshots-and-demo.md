# Screenshots & Demo Asset Guide

This guide tells you exactly which screens to capture, at what size, and how to
record a polished demo video. Replace the placeholder rows in the
[README](../README.md) screenshots section with the resulting files.

---

## 1. Screenshot plan

Save screenshots as **`docs/assets/*.png`** (1280×720 minimum, PNG, no window
chrome) and reference them from the README as `docs/assets/landing.png`.

| # | Screen | Route | How to set it up | Notes |
|---|---|---|---|---|
| 1 | **Landing page** | `/` | Default state | Full page, include hero + feature cards |
| 2 | **Upload flow** | `/identify` | Drag a photo onto the dropzone | Show drag state if possible |
| 3 | **Loading state** | `/results` | Upload, screenshot during spinner/skeleton | Demonstrates UX polish |
| 4 | **Prediction results** | `/results?id=…` | After prediction with a high-confidence breed | Show top-3 + confidence bars |
| 5 | **Grad-CAM visualization** | `/results` (explain tab) | Prediction with explanation enabled | Heatmap overlay + text explanation |
| 6 | **Low-confidence / unknown** | `/results` | Upload an out-of-distribution image (e.g. a chair) | Shows "not recognized" path + error state |
| 7 | **Breed profile** | `/breeds/Labrador%20Retriever` | Any breed with rich data | Temperament/care/health sections |
| 8 | **Breed comparison** | `/compare` | Select 2–3 breeds | Side-by-side layout |
| 9 | **Contribution form** | `/contribute` | Fill the form partially | Community flow |
| 10 | **History / recent** | `/history` | Requires MongoDB + a few predictions | If DB unavailable, skip |
| 11 | **Analytics dashboard** | `/admin` (analytics tab) | Requires MongoDB + seeded events | Overview cards + charts |
| 12 | **Admin moderation queue** | `/admin/contributions` | Requires `AUTH_REQUIRED=true` + JWT login | Do not capture credentials |
| 13 | **Mobile view** | any page | DevTools device emulation (iPhone 14 / Pixel 7) | 390×844 viewport |
| 14 | **Dark mode** | any page | Toggle theme to dark | Same screen as light for contrast comparison |
| 15 | **Error state** | `/api-status` or an identify error | Stop the backend, reload | Network-error toast/empty state |

### Capture rules

- **Consistent viewport** — 1440×900 for desktop shots; 390×844 for mobile.
- **No personal data** — blur any email addresses, IPs, or tokens (admin pages).
- **Same image across shots** — pick one photogenic dog photo (e.g.
  `frontend/public/examples/`) and reuse it so the story is coherent.
- **Dark + light pairs** — capture every key screen in both themes; pick the
  better one for the README and use the other for the "theme" section.
- **Retina / 2x zoom** for README images so they stay sharp in GitHub previews.

---

## 2. Demo video checklist

Target length: **2–3 minutes**, 1080p, landscape. Software: OBS Studio (free) or
CleanShot X. Narrate calmly; practice once before recording.

### Script outline

1. **0:00–0:15 — Hook.** "Ever wondered what breed that dog at the park is?
   Meet PetInsight AI — an open-source pet breed identifier that *shows you why*."
2. **0:15–0:45 — Upload + prediction.** Drag photo → wait for loading → top-3
   results with confidences.
3. **0:45–1:10 — Explainability.** Click "Explain" → Grad-CAM heatmap overlay →
   read the structured explanation aloud.
4. **1:10–1:35 — Breed profile + comparison.** Open profile, compare two breeds.
5. **1:35–2:00 — Community flywheel.** Submit a contribution → admin moderates →
   dataset version bumps → retrain triggers.
6. **2:00–2:20 — Analytics + ops.** Dashboard, `/metrics`, CI badge if visible.
7. **2:20–2:45 — Close.** "Open source, MIT licensed — try it, contribute, or
   read the system design docs." + GitHub link on screen.

### Recording checklist

- [ ] Resolution 1920×1080, 30 or 60 fps, no frame drops (OBS: 20 Mbps)
- [ ] Demo instance running locally (backend + frontend + Mongo) with **real**
      predictions (no stubbing)
- [ ] Grad-CAM warmed up (run one explain call before recording to avoid cold start)
- [ ] Microphone test; no keyboard sounds (gaming keyboards are loud)
- [ ] Close all unrelated tabs/notifications; disable screen sleep
- [ ] Mobile shot segment recorded via browser emulation (DevTools) or real phone
- [ ] Captions burned in (or .srt attached) — accessibility + non-native viewers
- [ ] Intro/outro cards with project name + links
- [ ] Export to `.mp4` (H.264), keep under 50 MB; thumbnail 1280×720

### Post-production

- Trim dead time; keep cuts at natural pauses.
- Add a 2-second fade to black between sections.
- Upload to GitHub as a release asset (`docs/assets/demo.mp4`) and/or YouTube —
  README embeds it via `https://github.com/…/releases/download/…`.

---

## 3. GIF loop (for README top)

A 10–15 s GIF of the upload → prediction → explanation loop (no audio, 640px
wide, < 5 MB) is the single highest-impact asset for a README. Make it from the
video with `ffmpeg`:

```bash
ffmpeg -i demo.mp4 -t 15 -vf "fps=12,scale=640:-1:flags=lanczos,split[s0][s1];\
[s0]palettegen[p];[s1][p]paletteuse" -loop 0 docs/assets/demo-loop.gif
```
