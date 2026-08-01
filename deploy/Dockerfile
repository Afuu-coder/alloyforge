# Steel Strength Predictor — API + frontend in one container.
FROM python:3.12-slim

# System libs some wheels (lightgbm, xgboost) expect at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install deps first so layer caches when only source changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App source + model bundle + data files (metrics/ranges/samples power the
# Insights, How-it-works, and preset features — the app is degraded without them).
COPY predict.py app.py ./
COPY steel_model_bundle.joblib ./
COPY metadata.json metrics.json ranges.json samples.json ./
COPY frontend ./frontend

ENV MODEL_BUNDLE_PATH=/app/steel_model_bundle.joblib \
    PORT=8000

EXPOSE 8000

# Single worker: the bundle is ~24MB and loaded per process.
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
