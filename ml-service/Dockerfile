FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV CUDA_VISIBLE_DEVICES=-1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ffmpeg \
    libsndfile1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY models ./models

COPY ml-service/pyproject.toml ./ml-service/pyproject.toml
COPY ml-service/app ./ml-service/app
COPY ml-service/config ./ml-service/config

RUN python -m pip install --upgrade pip && \
    python -m pip install \
    torch==2.7.1+cpu \
    torchaudio==2.7.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app/ml-service
RUN python -m pip install .

RUN mkdir -p /app/ml-service/data
VOLUME ["/app/ml-service/data"]

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
