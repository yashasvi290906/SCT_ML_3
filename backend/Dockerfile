# ── Build stage ─────────────────────────────────────────────────────
FROM python:3.13-slim AS builder

WORKDIR /build

# Install system dependencies required by OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# `torch==2.13.0+cpu` / `torchvision==0.28.0+cpu` live on PyTorch's CPU
# wheel index, not PyPI; `--extra-index-url` keeps every other package
# coming from PyPI while still resolving the +cpu builds.
RUN pip install --no-cache-dir --user \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# ── Runtime stage ──────────────────────────────────────────────────
FROM python:3.13-slim

WORKDIR /app

# Install runtime system deps only
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx libglib2.0-0 libsm6 libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user
RUN useradd --create-home --shell /usr/sbin/nologin appuser

COPY --from=builder /root/.local /home/appuser/.local

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/home/appuser/.local/bin:$PATH

# Application code (includes ml/pytorch/checkpoints/best_model.pth)
COPY . .

RUN chown -R appuser:appuser /app /home/appuser

USER appuser

# /api/v1/health always answers; /api/v1/ready reports model state.
# Graceful shutdown drains in-flight requests before exit.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/health', timeout=5)" || exit 1

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2", "--timeout-graceful-shutdown", "30"]
