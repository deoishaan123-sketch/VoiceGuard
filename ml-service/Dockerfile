FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# System tools required by VoiceGuard
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ffmpeg \
    libsndfile1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the pinned AI models and their source checkout
COPY models ./models

# Copy the backend application
COPY ml-service/pyproject.toml ./ml-service/pyproject.toml
COPY ml-service/app ./ml-service/app
COPY ml-service/config ./ml-service/config

# Install the same CUDA-enabled PyTorch versions used locally
RUN python -m pip install --upgrade pip && \
    python -m pip install \
    torch==2.7.1+cu128 \
    torchaudio==2.7.1+cu128 \
    --index-url https://download.pytorch.org/whl/cu128

# Install the VoiceGuard backend
WORKDIR /app/ml-service
RUN python -m pip install .

# SQLite-backed accounts/history, verification records, and speaker profiles
# live here. The files are deliberately excluded from the build context; mount
# this path to durable storage in production.
RUN mkdir -p /app/ml-service/data
VOLUME ["/app/ml-service/data"]

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
