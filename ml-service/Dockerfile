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

RUN COMMIT=$(python -c "import json; print(next(a['git_commit'] for a in json.load(open('/app/models/MODEL_MANIFEST.json', encoding='utf-8-sig'))['artifacts'] if a['id'] == 'aasist_source'))") && \
    git clone https://github.com/clovaai/aasist.git /tmp/aasist-source && \
    git -C /tmp/aasist-source checkout --detach "$COMMIT" && \
    rm -rf /app/models/aasist-source && \
    mv /tmp/aasist-source /app/models/aasist-source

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
