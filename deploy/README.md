# Steel Strength Predictor

Serves the NSGA-II cluster-wise regression model as a REST API with a web UI.
Give it a 14-element composition, get back the assigned cluster and three
predicted mechanical properties (yield strength, tensile strength, elongation).

## What's inside

```
deploy/
  app.py                     FastAPI service (API + serves the frontend)
  predict.py                 Inference module (loads the bundle, runs the pipeline)
  steel_model_bundle.joblib  Exported scalers + KMeans + per-cluster models (~24 MB)
  metadata.json              Human-readable feature/target/version info
  requirements.txt           Pinned deps (match the bundle's build environment)
  frontend/index.html        Single-page UI (no build step)
  Dockerfile                 Container build
  .env.example               Config template
```

## The inference pipeline

Two chains run off the same raw 14-element input — this mirrors the notebook exactly:

```
raw input (14 elements)
 ├─ cluster:     MinMaxScaler ──▶ KMeans.predict ──▶ cluster id
 └─ prediction:  median impute ──▶ StandardScaler ──▶ models[cluster][target].predict
```

The cluster picks which set of trained models runs. Each cluster has its own
best model per target (selected by NSGA-II in the notebook).

## Run locally

Use the same Python environment that produced the bundle — the joblib file is
sensitive to the scikit-learn / numpy versions in `requirements.txt`.

```bash
cd deploy
pip install -r requirements.txt
uvicorn app:app --port 8000
```

Then open http://localhost:8000 — the form is served by the API.

## API

Base URL: `http://localhost:8000`

### `GET /health`
Readiness probe. `{"status":"healthy","model_loaded":true}` when the bundle loads.

### `GET /api/model-info`
Feature names, targets (with labels/units), cluster count, sklearn version.

### `POST /api/predict`
Body — all 14 fields required, non-negative numbers:

```json
{
  "Fe": 60.5, "c": 0.02, "mn": 0.05, "si": 0.05, "cr": 0.01,
  "ni": 19.7, "mo": 2.95, "v": 0.01, "n": 0.0, "nb": 0.01,
  "co": 15.0, "w": 0.0, "al": 0.15, "ti": 1.55
}
```

Response:

```json
{
  "cluster": 2,
  "predictions": [
    {"key": "yield_strength",   "label": "Yield Strength",   "unit": "MPa", "value": 2525.9},
    {"key": "tensile_strength", "label": "Tensile Strength", "unit": "MPa", "value": 2604.5},
    {"key": "elongation",       "label": "Elongation",       "unit": "%",   "value": 5.3}
  ],
  "yield_strength": 2525.9,
  "tensile_strength": 2604.5,
  "elongation": 5.3,
  "selected_model": {"yield strength": "HuberRegressor", "...": "..."}
}
```

Example:

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Fe":60.5,"c":0.02,"mn":0.05,"si":0.05,"cr":0.01,"ni":19.7,"mo":2.95,"v":0.01,"n":0.0,"nb":0.01,"co":15.0,"w":0.0,"al":0.15,"ti":1.55}'
```

Errors: `422` for invalid/missing inputs, `503` if the model bundle is missing,
`500` for an unexpected inference failure.

## Docker

```bash
cd deploy
docker build -t steel-predictor .
docker run -p 8000:8000 steel-predictor
```

## Deploy to the cloud

Any host that runs a container or a Python web process works (Render, Railway,
Fly.io, Cloud Run). The essentials:

- Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Ship `steel_model_bundle.joblib` alongside the code (it's required at startup).
- Keep `requirements.txt` pinned — a different scikit-learn can break unpickling.
- One worker is fine; each worker loads its own ~24 MB copy of the bundle.

## Config

Copy `.env.example` to `.env` if you want to override defaults. Currently the
only knob is `MODEL_BUNDLE_PATH` (absolute path to the `.joblib`), useful if you
store the bundle outside the app directory.

## Regenerating the bundle

The bundle is produced by the export cell (Cell 29) in `model_nsg_final.ipynb`.
Re-run the full notebook, then that cell writes `deploy/steel_model_bundle.joblib`
and `deploy/metadata.json`. If you upgrade scikit-learn, regenerate the bundle
and re-pin `requirements.txt` to match.

## Note on security

The API has no authentication and CORS is open (`*`) so a separately-hosted
frontend can call it. That's fine for local use or a private network. Before
putting it on the public internet, put it behind an auth layer / API gateway or
restrict CORS to your frontend's origin.
