# MoultGPT — vision/ backend image (RF-DETR + tiled rescue + hybrid XGBoost with BioCLIP-2 + FastSAM, CPU inference)
#
# Model weights (vision/models/*.pt, *.pkl) are NOT baked into the image —
# mount them as a volume (see docker-compose.yml) so the image stays
# reasonably sized and weights can be swapped without a rebuild.

FROM python:3.12-slim AS base

# libgl1/libglib2.0-0: required by opencv (pulled in transitively by
# ultralytics) even in headless deployments — omitting them causes an
# ImportError at container start, not at build time.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Install the CPU-only torch wheel explicitly first (the default PyPI wheel
# pulls in ~2GB of CUDA/nvidia-* deps that are useless without a GPU); pip
# then sees torch/torchvision already satisfied when installing the rest.
RUN pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY backend/ backend/

# rfdetr_final.pth and stage_hybrid.pkl: scripts/training/train_final_models.py --fold all.
# BioCLIP-2 weights are downloaded from the Hugging Face Hub on first start and cached in
# HF_HOME (inside the mounted models volume, so they are downloaded only once).
ENV DETECTOR_WEIGHTS=/app/models/rfdetr_final.pth \
    STAGE_MODEL_PATH=/app/models/stage_hybrid.pkl \
    HF_HOME=/app/models/hf_cache \
    FASTSAM_WEIGHTS=/app/models/FastSAM-x.pt \
    USE_CUDA=false \
    USE_MPS=false \
    PORT=5001

EXPOSE 5001

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -f http://localhost:5001/healthz || exit 1

WORKDIR /app/backend
CMD ["python", "app.py"]
