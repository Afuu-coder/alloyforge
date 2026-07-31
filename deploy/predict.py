"""
Inference module for the NSGA-II steel-strength model bundle.

Reproduces the notebook's two-chain pipeline exactly:

    Cluster assignment : raw -> MinMaxScaler -> KMeans.predict
    Target prediction  : raw -> median impute -> StandardScaler -> model.predict

Public API:
    predict(composition: dict) -> dict
    get_model_info() -> dict
    FEATURE_NAMES, TARGET_NAMES  (module constants after first load)
"""
from __future__ import annotations

import os
import json
import warnings
from functools import lru_cache
from typing import Any

import numpy as np
import joblib

_BUNDLE_PATH = os.environ.get(
    "MODEL_BUNDLE_PATH",
    os.path.join(os.path.dirname(__file__), "steel_model_bundle.joblib"),
)

# Pretty labels + units for the frontend / API responses.
_TARGET_LABELS = {
    "yield strength": {"label": "Yield Strength", "unit": "MPa", "key": "yield_strength"},
    "tensile strength": {"label": "Tensile Strength", "unit": "MPa", "key": "tensile_strength"},
    "elongation": {"label": "Elongation", "unit": "%", "key": "elongation"},
}


@lru_cache(maxsize=1)
def _load_bundle() -> dict[str, Any]:
    if not os.path.exists(_BUNDLE_PATH):
        raise FileNotFoundError(
            f"Model bundle not found at {_BUNDLE_PATH}. "
            "Run the export cell (Cell 29) in model_nsg_final.ipynb first."
        )
    return joblib.load(_BUNDLE_PATH)


def _feature_names() -> list[str]:
    # Display-cased names, in the model's expected order.
    return list(_load_bundle()["feature_names_display"])


def _target_names() -> list[str]:
    return list(_load_bundle()["target_names"])


def _coerce_inputs(composition: dict) -> np.ndarray:
    """Validate and order the 14 composition inputs into a (1, 14) array.

    Returned as a plain numpy array in the model's canonical feature order.
    The fitted transformers in the bundle were fit on differently-cased
    column names (imputer on lowercase 'fe', StandardScaler on a bare array),
    so a positional array — not a named DataFrame — is what keeps every
    transform consistent. sklearn emits a benign "valid feature names"
    UserWarning for the array path; we silence it in `predict`.
    """
    names = _feature_names()
    # Accept either exact display keys or a case-insensitive match.
    lookup = {k.lower(): k for k in composition}
    row = []
    missing = []
    for feat in names:
        src_key = feat if feat in composition else lookup.get(feat.lower())
        if src_key is None:
            missing.append(feat)
            continue
        val = composition[src_key]
        try:
            row.append(float(val))
        except (TypeError, ValueError):
            raise ValueError(f"Feature '{feat}' must be numeric, got {val!r}.")
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    arr = np.asarray(row, dtype=float).reshape(1, -1)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input contains NaN or infinite values.")
    return arr


def predict(composition: dict) -> dict:
    """
    Predict the three mechanical properties from a 14-element composition.

    Parameters
    ----------
    composition : dict
        Keys are the element symbols (Fe, c, mn, si, cr, ni, mo, v, n, nb,
        co, w, al, ti); values are numeric. Keys are matched
        case-insensitively.

    Returns
    -------
    dict
        {
          "cluster": int,
          "predictions": [
             {"key","label","unit","value"}, ...   # ordered
          ],
          "yield_strength": float,
          "tensile_strength": float,
          "elongation": float,
        }
    """
    bundle = _load_bundle()
    x = _coerce_inputs(composition)

    # The transformers were fit with named columns (imputer) or a bare array
    # (StandardScaler); passing the positional array is correct but trips a
    # benign "X does not have valid feature names" UserWarning. Silence it.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names",
            category=UserWarning,
        )

        # --- cluster assignment chain ---
        x_mm = bundle["minmax_scaler"].transform(x)
        cluster = int(bundle["kmeans"].predict(x_mm)[0])

        # --- prediction chain ---
        x_imp = bundle["feature_imputer"].transform(x)
        x_std = bundle["standard_scaler"].transform(x_imp)

        per_target = bundle["models"].get(cluster)
        if per_target is None:
            raise RuntimeError(f"No trained models found for cluster {cluster}.")

        result: dict[str, Any] = {"cluster": cluster, "predictions": []}
        for t in bundle["target_names"]:
            model = per_target.get(t)
            if model is None:
                raise RuntimeError(f"No model for target '{t}' in cluster {cluster}.")
            value = float(model.predict(x_std)[0])
            meta = _TARGET_LABELS.get(
                t, {"label": t.title(), "unit": "", "key": t.replace(" ", "_")}
            )
            conf = _confidence_for(cluster, t)
            result["predictions"].append(
                {
                    "key": meta["key"],
                    "label": meta["label"],
                    "unit": meta["unit"],
                    "value": value,
                    "confidence_r2": conf,          # cluster CV R2 (0..1) or None
                    "model": type(model).__name__,
                }
            )
            result[meta["key"]] = value

    result["selected_model"] = bundle.get("selected_model_names", {}).get(cluster, {})
    result["out_of_range"] = _out_of_range(composition)
    return result


def _confidence_for(cluster: int, target: str):
    """Cross-validated R2 for a cluster/target, as a 0..1 confidence proxy."""
    m = _load_metrics()
    if not m:
        return None
    cv = m.get("per_cluster_cv", {}).get(str(cluster), {}).get(target, {})
    r2 = cv.get("r2_mean")
    if r2 is None:
        return None
    # clamp to [0,1] so tiny-cluster negative folds don't render weirdly
    return round(max(0.0, min(1.0, float(r2))), 4)


def _out_of_range(composition: dict) -> dict:
    """Flag which inputs fall outside the training dataset's observed range."""
    ranges = get_ranges().get("feature_ranges", {})
    flags = {}
    lookup = {k.lower(): k for k in composition}
    for feat, r in ranges.items():
        src = feat if feat in composition else lookup.get(feat.lower())
        if src is None:
            continue
        try:
            v = float(composition[src])
        except (TypeError, ValueError):
            continue
        if v < r["min"] or v > r["max"]:
            flags[feat] = {"value": v, "min": r["min"], "max": r["max"]}
    return flags


def get_model_info() -> dict:
    """Return metadata for the frontend (features, targets, clusters)."""
    b = _load_bundle()
    return {
        "feature_names": b["feature_names_display"],
        "target_names": b["target_names"],
        "target_labels": [
            {
                "raw": t,
                "label": _TARGET_LABELS.get(t, {}).get("label", t.title()),
                "unit": _TARGET_LABELS.get(t, {}).get("unit", ""),
                "key": _TARGET_LABELS.get(t, {}).get("key", t.replace(" ", "_")),
            }
            for t in b["target_names"]
        ],
        "n_clusters": b["n_clusters"],
        "sklearn_version": b.get("sklearn_version", "unknown"),
        "selected_model_names": {
            str(k): v for k, v in b.get("selected_model_names", {}).items()
        },
    }


_METRICS_PATH = os.path.join(os.path.dirname(__file__), "metrics.json")
_RANGES_PATH = os.path.join(os.path.dirname(__file__), "ranges.json")
_SAMPLES_PATH = os.path.join(os.path.dirname(__file__), "samples.json")


@lru_cache(maxsize=1)
def _load_metrics() -> dict:
    if not os.path.exists(_METRICS_PATH):
        return {}
    with open(_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_metrics() -> dict:
    """Honest cross-validated metrics + feature importances for the site."""
    m = _load_metrics()
    info = get_model_info()
    return {
        **m,
        "target_labels": info["target_labels"],
        "selected_model_names": info["selected_model_names"],
        "n_clusters": info["n_clusters"],
    }


@lru_cache(maxsize=1)
def get_ranges() -> dict:
    """Per-feature and per-target min/max/mean from the training dataset."""
    if not os.path.exists(_RANGES_PATH):
        return {"feature_ranges": {}, "target_ranges": {}}
    with open(_RANGES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def get_samples() -> list:
    """A handful of real training rows for the 'load real sample' feature."""
    if not os.path.exists(_SAMPLES_PATH):
        return []
    with open(_SAMPLES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# Convenience constants (lazy — only populated when bundle is available).
try:
    FEATURE_NAMES = _feature_names()
    TARGET_NAMES = _target_names()
except FileNotFoundError:
    FEATURE_NAMES = []
    TARGET_NAMES = []


if __name__ == "__main__":
    # Quick smoke test using a representative composition.
    demo = {
        "Fe": 60.5, "c": 0.02, "mn": 0.05, "si": 0.05, "cr": 0.01,
        "ni": 19.7, "mo": 2.95, "v": 0.01, "n": 0.0, "nb": 0.01,
        "co": 15.0, "w": 0.0, "al": 0.15, "ti": 1.55,
    }
    from pprint import pprint
    pprint(predict(demo))
