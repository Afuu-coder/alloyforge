<div align="center">

<img src="deploy/frontend/assets/favicon.svg" width="76" height="76" alt="AlloyForge logo" />

# AlloyForge

### Predict ultra-high-strength steel mechanical properties from elemental composition

A machine-learning system that routes a 14-element alloy composition to a **specialist cluster model** and predicts three mechanical properties — **yield strength, tensile strength, and elongation** — in milliseconds. Built on 312 validated steel samples, cluster-wise **NSGA-II** model selection, and a polished, no-build-step web app.

<br/>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

**🌐 Live demo: [alloyforge.vercel.app](https://alloyforge.vercel.app)** · API: [alloyforge-api.onrender.com](https://alloyforge-api.onrender.com)

**[Overview](#-what-it-does) · [The Science](#-the-science) · [Pipeline](#-the-inference-pipeline) · [Performance](#-model-performance) · [Web App](#-the-web-app) · [Quickstart](#-quickstart) · [API](#-api-reference) · [Deploy](#-deployment)**

</div>

---

## ✨ What it does

Steel design normally means expensive, slow trial-and-error in a lab. AlloyForge inverts that: **type in a composition, get instant property predictions** grounded in a real dataset of ultra-high-strength steels.

Give it the weight-percent of 14 alloying elements —

> Fe · C · Mn · Si · Cr · Ni · Mo · V · N · Nb · Co · W · Al · Ti

— and it returns:

| Property | Unit | Trained range |
|---|---|---|
| **Yield strength** | MPa | 1006 – 2510 |
| **Tensile strength** | MPa | 1019 – 2570 |
| **Elongation** | % | 2 – 35 |

…along with the **cluster** your alloy was routed to, a **confidence score** (cross-validated R²) per property, and **out-of-range warnings** when an element falls outside the training envelope.

The key idea: rather than one global model fighting the heterogeneity of composition space, AlloyForge partitions steels into **5 alloy families** and trains a dedicated specialist for each family × property. An 18Ni maraging steel and a 9Cr ferritic steel obey different structure–property physics — so they get different models.

---

## 🔬 The science

### 1. Dataset

**312 ultra-high-strength steel samples**, each recording 14 alloying elements and 3 mechanical properties. Missing elongation values were imputed and the imputation audited (`dataset_with_imputed_elongation.csv`, `elongation_imputation_summary.csv`).

### 2. Clustering — find the alloy families

Features are MinMax-scaled to `[0, 1]`, then **K-Means (k = 5)** partitions the dataset by composition similarity. Each cluster is a distinct alloy family with characteristic microstructure and property relationships:

| Cluster | Samples | Character (from feature importance) |
|:---:|:---:|---|
| **0** | 96 | C / Si / Mo driven — tempered-martensite family |
| **1** | 103 | Al / Co dominated — precipitation-strengthened |
| **2** | 65 | C / Ti / Fe — maraging-type, fine intermetallics |
| **3** | 28 | Ti / Fe driven — small specialty family |
| **4** | 20 | C / Cr / V — carbide-strengthened, smallest family |

### 3. Model selection — NSGA-II per cluster

For **every cluster × target** (15 combinations), a **NSGA-II genetic optimizer** searches a candidate pool of regressors and converges on the Pareto-optimal choice, balancing accuracy against complexity. The pool spans linear, kernel, ensemble, and boosting families:

> Ridge · SVR · AdaBoost · ExtraTrees · XGBoost · HuberRegressor · SGD

The winners actually selected per cluster:

| Cluster | Yield | Tensile | Elongation |
|:---:|:---|:---|:---|
| 0 | AdaBoost | AdaBoost | AdaBoost |
| 1 | ExtraTrees | ExtraTrees | ExtraTrees |
| 2 | Huber | Huber | Huber |
| 3 | XGBoost | XGBoost | XGBoost |
| 4 | SGD | SGD | SGD |

Different families genuinely want different algorithms — that's the whole point of doing it per-cluster.

### 4. Interpretability — SHAP

Every selected model is explained with **SHAP** (`Global_SHAP_Results/`, per-cluster SHAP plots). This is where the "cluster character" descriptions above come from: e.g. cluster 1's yield strength is overwhelmingly driven by **Al** (importance ≈ 0.98), while cluster 4's is driven by **C** (≈ 0.81).

---

## 🔀 The inference pipeline

Two chains run off the same raw 14-element input. The first decides *which* models run; the second runs them. This mirrors the training notebook exactly — the scalers are the fitted objects from training, not reconstructions.

```
                        raw input (14 elements)
                               │
              ┌────────────────┴────────────────┐
              ▼                                  ▼
     ┌─────────────────┐              ┌──────────────────────┐
     │  STAGE 1: ROUTE │              │  STAGE 2: PREDICT     │
     ├─────────────────┤              ├──────────────────────┤
     │  MinMaxScaler    │             │  SimpleImputer (median)│
     │       ▼          │             │           ▼            │
     │  KMeans.predict  │──cluster──▶ │  StandardScaler         │
     │       ▼          │   id (0–4)  │           ▼            │
     │   cluster 0–4    │             │  models[cluster][target]│
     └─────────────────┘              │           ▼            │
                                      │  yield · tensile · elong│
                                      └──────────────────────┘
```

**Why the two scalers differ:** the MinMax scaler defines the geometry K-Means was fit on (so cluster assignment is consistent), while the StandardScaler is what the regressors were trained against. Swapping them would silently produce wrong predictions — which is exactly why the model bundle ships the *fitted* scalers rather than re-deriving them at load time.

Only **3 of the 15 models** execute per request — the 3 belonging to the routed cluster.

---

## 📊 Model performance

Two numbers matter, and they tell different stories. **In-sample R²** is optimistic (the model has seen the data). **5-fold cross-validated R²** is the honest, out-of-sample estimate — it's what the UI reports as confidence.

### Overall (pooled across clusters)

| Property | In-sample R² | **CV R²** | CV std |
|---|:---:|:---:|:---:|
| Yield strength | 0.90 | **0.90** | ±0.04 |
| Tensile strength | 0.93 | **0.93** | ±0.02 |
| Elongation | 0.84 | **0.84** | ±0.07 |

Pooled cross-validated R² of **0.84–0.93** — strong and stable.

### Per-cluster — read this honestly

The cluster-wise CV numbers expose where the model is trustworthy and where it isn't. Large clusters generalize; tiny clusters (3, n=28 and 4, n=20) **overfit** — perfect in-sample R² (1.0) collapses to negative CV R², the classic small-sample signature.

| Cluster | n | Yield CV R² | Tensile CV R² | Elong. CV R² | Verdict |
|:---:|:---:|:---:|:---:|:---:|---|
| 0 | 96 | 0.38 | 0.63 | 0.26 | moderate |
| 1 | 103 | 0.84 | 0.84 | 0.26 | strong (yield/tensile) |
| 2 | 65 | 0.72 | 0.72 | 0.21 | good (strength) |
| 3 | 28 | −0.71 | −0.06 | −0.11 | ⚠ too little data |
| 4 | 20 | −2.81 | −7.56 | −1.79 | ⚠ rough estimates only |

> **Design implication:** predictions for compositions that route to clusters **3 or 4** should be treated as ballpark, not design guarantees. The overall pooled metric is excellent, but per-family confidence varies — the app surfaces this via the per-property confidence badge.

---

## 🖥 The web app

A polished, **zero-build-step** frontend (vanilla HTML/CSS/JS — no framework, no bundler) with five pages:

| Page | What's there |
|---|---|
| **Predictor** | 14 synced slider + number inputs, 6 real-alloy presets (9Cr–1Mo, 18Ni–300, 304 stainless, M50 tool, 4340, A-286), live out-of-range highlighting, animated result tiles with confidence badges and range bars |
| **How it works** | The two-stage pipeline visualized; the per-cluster model-selection table |
| **Insights** | Cross-validated R² charts and permutation feature-importance rankings, toggleable per target |
| **Docs** | The full research pipeline told as a 6-stage visual story — dataset → clustering → NSGA-II selection → SHAP → cross-validated performance — with curated notebook figures (WebP, lazy-loaded, click-to-zoom lightbox), plus a link to the complete executed notebook rendered as HTML |
| **History & Compare** | Every prediction stored in `localStorage`; select any two to compare side-by-side; export to CSV/JSON |
| **About** | Dataset, methodology, limitations, and stack |

Design details worth noting:
- **Light + dark themes**, respecting `prefers-color-scheme`, toggle persisted to `localStorage`.
- **Validated color palette** — categorical hues checked for colorblind-safe separation; identity never carried by color alone.
- **Atomic-lattice logo** (inline SVG + gradient favicon), fully self-contained.
- **Responsive** down to mobile, with a burger nav.

The frontend talks to the API through a single hook — `window.API_BASE` in [`assets/config.js`](deploy/frontend/assets/config.js) — so it runs same-origin behind the API *or* as a static site pointing at a remote backend, no code change.

---

## 📁 Project structure

```
.
├── model_nsg_final.ipynb        ← training notebook (clustering → NSGA-II → SHAP → export)
├── steel_strength.csv           ← source dataset (312 samples)
├── render.yaml                  ← Render blueprint (deploys the API)
├── vercel.json                  ← Vercel config (deploys the frontend)
│
├── deploy/                      ← the deployable application
│   ├── app.py                   ← FastAPI service (API + serves frontend)
│   ├── predict.py               ← inference module (loads bundle, runs pipeline)
│   ├── build_model.py           ← rebuilds the bundle from notebook outputs
│   ├── steel_model_bundle.joblib← scalers + KMeans + 15 models (~24 MB) — required at startup
│   ├── metadata.json            ← feature/target/version info
│   ├── metrics.json             ← in-sample + CV metrics + feature importances
│   ├── ranges.json / samples.json ← guardrails + preset alloys
│   ├── requirements.txt         ← pinned deps (must match the bundle)
│   ├── Dockerfile               ← container build
│   └── frontend/                ← the web app
│       ├── index.html · models.html · insights.html · docs.html · notebook.html · history.html · about.html
│       └── assets/  app.css · common.js · docs.css · config.js · favicon.svg
│                    docs/  ← curated notebook figures (WebP) + rendered notebook
│
└── (SHAP plots, Pareto fronts, per-cluster CSVs — research artifacts)
```

---

## 🚀 Quickstart

> Requires **Python 3.12**. Use the pinned deps — the joblib bundle is sensitive to the exact scikit-learn / numpy versions it was created with.

```bash
git clone <your-repo-url>
cd Amritwer/deploy

python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate

pip install -r requirements.txt
uvicorn app:app --port 8000
```

Open **http://localhost:8000** — the full web app is served by the API. That's it; no separate frontend build.

### Or with Docker

```bash
cd deploy
docker build -t alloyforge .
docker run -p 8000:8000 alloyforge
```

### Sanity-check the model without the server

```bash
cd deploy
python -c "from predict import predict; import json; \
print(json.dumps(predict({'Fe':60.5,'c':0.02,'mn':0.05,'si':0.05,'cr':0.01,'ni':19.7,'mo':2.95,'v':0.01,'n':0.0,'nb':0.01,'co':15.0,'w':0.0,'al':0.15,'ti':1.55}), indent=2))"
```

---

## 🔌 API reference

Base URL: `http://localhost:8000` · CORS open by default · interactive docs at `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Readiness probe — `{"status":"healthy","model_loaded":true}` |
| `GET` | `/api/model-info` | Feature names, targets, cluster count, sklearn version |
| `GET` | `/api/metrics` | In-sample + CV metrics, feature importances, cluster sizes |
| `GET` | `/api/ranges` | Per-element + per-target dataset ranges |
| `GET` | `/api/samples` | Real training rows powering the preset buttons |
| `POST` | `/api/predict` | Predict 3 properties from 14 inputs |

### `POST /api/predict`

**Request** — all 14 fields required, non-negative:

```json
{
  "Fe": 60.5, "c": 0.02, "mn": 0.05, "si": 0.05, "cr": 0.01,
  "ni": 19.7, "mo": 2.95, "v": 0.01, "n": 0.0, "nb": 0.01,
  "co": 15.0, "w": 0.0, "al": 0.15, "ti": 1.55
}
```

**Response:**

```json
{
  "cluster": 2,
  "predictions": [
    {"key":"yield_strength",   "label":"Yield Strength",   "unit":"MPa","value":2525.9,"confidence_r2":0.72,"model":"HuberRegressor"},
    {"key":"tensile_strength", "label":"Tensile Strength", "unit":"MPa","value":2604.4,"confidence_r2":0.72,"model":"HuberRegressor"},
    {"key":"elongation",       "label":"Elongation",       "unit":"%",  "value":6.8,   "confidence_r2":0.21,"model":"HuberRegressor"}
  ],
  "yield_strength": 2525.9,
  "tensile_strength": 2604.4,
  "elongation": 6.8,
  "selected_model": {"yield strength":"HuberRegressor","tensile strength":"HuberRegressor","elongation":"HuberRegressor"},
  "out_of_range": {}
}
```

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Fe":60.5,"c":0.02,"mn":0.05,"si":0.05,"cr":0.01,"ni":19.7,"mo":2.95,"v":0.01,"n":0.0,"nb":0.01,"co":15.0,"w":0.0,"al":0.15,"ti":1.55}'
```

**Errors:** `422` invalid/missing inputs · `503` model bundle missing · `500` unexpected inference failure.

---

## ☁ Deployment

The recommended topology splits the two concerns: the **heavy API** (FastAPI + the 24 MB model) runs on **Render**; the **static frontend** runs on **Vercel** and points at the Render URL. Vercel can't host the backend — the model bundle plus scientific-Python deps blow past serverless function limits — so this split is the natural fit.

```
   Browser ──▶  Vercel (static frontend)  ──API calls──▶  Render (FastAPI + model)
                window.API_BASE ─────────────────────────────┘
```

Both configs are committed at the repo root — [`render.yaml`](render.yaml) and [`vercel.json`](vercel.json).

### 1 · Backend → Render

1. Push this repo to GitHub. **The `deploy/steel_model_bundle.joblib` (~24 MB) must be committed** — Render builds the image from it. It's under GitHub's 100 MB limit, so no Git LFS needed; the root `.gitignore` force-keeps it.
2. In the Render dashboard: **New + → Blueprint → select this repo.** Render reads `render.yaml` and builds `deploy/Dockerfile` with `deploy/` as context.
3. Wait for the build; note the service URL, e.g. `https://alloyforge-api.onrender.com`.
4. Confirm it's live: `curl https://<your-service>.onrender.com/health`.

`render.yaml` sets the Docker runtime, `/health` health check, `PORT`, and `MODEL_BUNDLE_PATH`. One worker is intentional — each worker loads its own copy of the bundle.

> On Render's **free** plan the service sleeps after inactivity and cold-starts on the next request (bundle load takes a few seconds). The **starter** plan keeps it warm.

### 2 · Frontend → Vercel

1. Point the Render URL at the frontend by editing **[`deploy/frontend/assets/config.js`](deploy/frontend/assets/config.js)**:
   ```js
   window.API_BASE = "https://alloyforge-api.onrender.com";  // no trailing slash
   ```
   Commit the change.
2. In Vercel: **New Project → import this repo.** `vercel.json` already sets the output directory to `deploy/frontend` with clean URLs — no build command, it's static.
3. Deploy. The Vercel site now calls the Render API cross-origin (CORS is open on the backend).

### Single-host alternative

Don't want two platforms? **Deploy only to Render.** FastAPI already serves the frontend at `/`, so the whole app lives at one URL with zero CORS/API_BASE wiring — leave `config.js` empty and skip Vercel entirely.

### Security note

The API ships with **no authentication and open CORS (`*`)** so a separately-hosted frontend can reach it — fine for local use, demos, or a private network. Before exposing it publicly, put it behind an auth layer / API gateway or restrict CORS to your frontend's origin.

---

## 🔁 Regenerating the model bundle

The bundle is produced by the export cell in `model_nsg_final.ipynb` (kept in the project working tree, not committed to this lean repo). Re-run the full notebook and that cell writes `deploy/steel_model_bundle.joblib` + `deploy/metadata.json`. If you upgrade scikit-learn, **regenerate the bundle and re-pin `requirements.txt` to match** — a mismatched sklearn can fail to unpickle.

---

## ⚠ Limitations

- **Interpolation only.** Reliable within the training envelope; extrapolation to novel systems (high-entropy alloys, Al-rich steels) is unvalidated.
- **Composition in, properties out — no processing history.** Heat treatment, forming path, and grain size aren't inputs. Two identical compositions with different tempering get the same prediction.
- **Small clusters (3, 4) are weak.** Their CV R² is negative; treat their outputs as rough estimates.
- **No per-prediction uncertainty.** Confidence badges reflect cluster-level CV R², not a prediction interval.

---

## 🧰 Tech stack

**ML / training** — Python · scikit-learn 1.6 · NSGA-II genetic optimization · SHAP · Jupyter
**Backend** — FastAPI · Uvicorn · Pydantic v2 · joblib
**Frontend** — Vanilla HTML/CSS/JS · no build step · `localStorage` persistence
**Infra** — Docker · Render (API) · Vercel (frontend)

---

<div align="center">

**AlloyForge** — cluster-wise NSGA-II model selection · 5 specialist clusters · 15 tuned models
Built with scikit-learn, FastAPI, and vanilla JS.

<sub>Educational / research tool. Not a substitute for experimental validation in alloy design.</sub>

</div>
