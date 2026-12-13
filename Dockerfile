FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SERVE_LOCAL_FRONTEND=false \
    MODEL_PATH=/app/artifacts/multimodal_best.keras \
    CALIBRATION_PATH=/app/artifacts/calibration.json \
    LOOKUP_PATH=/app/artifacts/lookups.json \
    HISTORY_SQLITE_PATH=/app/data/predictions.db

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serving.txt .
RUN pip install --upgrade pip && pip install -r requirements-serving.txt

COPY configs ./configs
COPY src ./src
COPY scripts/fetch_artifacts.py ./scripts/fetch_artifacts.py
COPY outputs/ablation_results.json ./outputs/ablation_results.json
COPY outputs/plots ./outputs/plots

RUN mkdir -p /app/artifacts /app/data \
    && useradd -m appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["sh", "-c", "python scripts/fetch_artifacts.py && exec uvicorn src.api.app:app --host 0.0.0.0 --port 8000"]
