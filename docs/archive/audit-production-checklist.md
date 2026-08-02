# Production Checklist

> Use this checklist before deploying PetInsight AI to production.

---

## 1. Environment & Secrets

- [ ] `MONGODB_URI` set in Render Dashboard (not committed to git)
- [ ] `CLOUDINARY_CLOUD_NAME`, `CLOUDINARY_API_KEY`, `CLOUDINARY_API_SECRET` set (if using image hosting)
- [ ] `CORS_ORIGINS` set to the exact Vercel frontend URL (e.g. `["https://petinsight.vercel.app"]`)
- [ ] `ENVIRONMENT=production`
- [ ] `STRUCTURED_LOG=true` (enables JSON logging for log aggregation)
- [ ] All secrets are **Render environment secrets** or **Vercel Environment Variables** — never in `.env` files committed to git

---

## 2. Database (MongoDB Atlas)

- [ ] Atlas cluster is **M0 (free tier)** or higher
- [ ] Network access whitelist includes Render's egress IPs (0.0.0.0/0 with IP access list enabled)
- [ ] Database user created with read/write privileges
- [ ] Connection string format: `mongodb+srv://<user>:<password>@<cluster>.mongodb.net`
- [ ] Indexes created automatically on first connection (see `database/collections.py`)
- [ ] Verify `GET /startup-validation` reports `database: pass`

---

## 3. Model & Dataset

- [ ] Trained model exists in `backend/models/` — `model.pkl`, `scaler.pkl`, `label_encoder.pkl`, `training_metadata.json`
- [ ] Dataset files in `backend/datasets/processed/` — `features.npy`, `labels.npy`, `metadata.json`
- [ ] Breed knowledge populated in `backend/knowledge/breeds.json` (at least the breeds present in the dataset)
- [ ] Verify `GET /model-info` returns expected metadata
- [ ] Verify `POST /predict` with a sample image returns correct predictions
- [ ] Verify `GET /startup-validation` reports `model: pass`

---

## 4. Security

- [ ] `RATE_LIMIT_ENABLED=true` (default)
- [ ] `MAX_UPLOAD_SIZE_MB=10` (matches allowed file size)
- [ ] Image validation by magic bytes active (rejects renamed `.exe` → `.jpg`)
- [ ] CORS origins locked to the specific frontend domain (not `*`)
- [ ] `poweredByHeader: false` in `next.config.ts` (hides `X-Powered-By: Next.js`)
- [ ] Stack traces disabled in API error responses

---

## 5. Frontend

- [ ] `NEXT_PUBLIC_API_URL` points to the Render backend URL
- [ ] `npm run build` succeeds with no errors
- [ ] All routes return HTTP 200 (no client-side-only pages that 404 on reload)
- [ ] Image optimization (`next.config.ts`) uses Cloudinary remote pattern

---

## 6. Monitoring & Health

- [ ] **Render health check**: path `/health` — 30s interval, 40s start period, 3 retries
- [ ] **Deep validation**: `GET /startup-validation` returns overall `pass` status
- [ ] Structured JSON logging enabled (`STRUCTURED_LOG=true`) for log shipping to ELK / Datadog / Axiom
- [ ] Rate limiting active on upload and predict endpoints

---

## 7. Performance

- [ ] Model preloaded at app startup (lifespan — not lazy on first request)
- [ ] `/model-info` response cached (reads disk only when mtime changes)
- [ ] Frontend AVIF/WebP image optimization enabled
- [ ] Rate limiters tuned to expected traffic (default: 20/min upload, 30/min predict, 60/min admin)

---

## 8. Final Smoke Tests

```bash
# 1. Root
curl https://your-backend.onrender.com/

# 2. Health
curl https://your-backend.onrender.com/health

# 3. Startup validation
curl https://your-backend.onrender.com/startup-validation

# 4. Model info
curl https://your-backend.onrender.com/model-info

# 5. Prediction (with an image file)
curl -X POST https://your-backend.onrender.com/predict \
  -F "file=@/path/to/cat.jpg"

# 6. Frontend loads
curl -s https://your-frontend.vercel.app/ | head -20

# 7. API proxy works (frontend → backend)
curl https://your-frontend.vercel.app/ -> should load HTML
```

---

## 9. Post-Deploy

- [ ] Monitor Render logs for startup errors
- [ ] Verify MongoDB connection in logs: `Connected to MongoDB — database=petinsight_ai`
- [ ] Run a test prediction from the frontend `/identify` page
- [ ] Run a test contribution from the frontend `/contribute` page
- [ ] Verify admin page loads contribution list
- [ ] Set up uptime monitoring (e.g. Better Uptime, Pingdom) on `/health`
- [ ] Set up error alerting (Render integrates with Slack, email)
