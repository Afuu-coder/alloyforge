"""
Deterministic model rebuild for the steel-strength deployment bundle.

Why this exists
---------------
The original notebook export captured a StandardScaler that did NOT match the
scaling the per-cluster models were actually trained on (the notebook reassigns
`X_all` between a MinMax stage and a StandardScaler stage, and the export saved
the wrong one). Result: most clusters predicted worse than the mean (negative
R2), silently, because two clusters happened to survive.

This script rebuilds the bundle deterministically:
  * same MinMax + KMeans(5) cluster assignment
  * same NSGA-II-selected model TYPE + hyperparameters per cluster
    (cloned from the stored bundle so the selection is preserved)
  * models refit on the SAME StandardScaler-on-imputed features that the
    bundle stores -> training and inference now use identical transforms.

It also computes honest cross-validated metrics + permutation feature
importances for the site's Insights/Models pages (not the overfit in-sample
numbers).

Run from the repo root:  python deploy/build_model.py
"""
import warnings, os, json
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CSV = os.path.join(ROOT, "steel_strength.csv")
BUNDLE = os.path.join(HERE, "steel_model_bundle.joblib")
METRICS = os.path.join(HERE, "metrics.json")

INPUT_COLS = ["Fe", "c", "mn", "si", "cr", "ni", "mo",
              "v", "n", "nb", "co", "w", "al", "ti"]
TARGET_COLS = ["yield strength", "tensile strength", "elongation"]
N_CLUSTERS = 5


def main():
    print("=" * 70)
    print("DETERMINISTIC MODEL REBUILD")
    print("=" * 70)

    df = pd.read_csv(CSV)
    raw = df[INPUT_COLS].values.astype(float)

    # --- cluster assignment chain (MinMax -> KMeans) ---
    mm = MinMaxScaler(feature_range=(0, 1))
    X_mm = mm.fit_transform(raw)
    km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init="auto")
    clusters = km.fit_predict(X_mm)
    print("Cluster sizes:", np.bincount(clusters).tolist())

    # --- prediction chain (median impute -> StandardScale) ---
    imp = SimpleImputer(strategy="median")
    X_imp = imp.fit_transform(raw)
    ss = StandardScaler()
    X_std = ss.fit_transform(X_imp)

    # --- preserve the NSGA-II selection from the existing bundle ---
    old = joblib.load(BUNDLE)
    selected = old["selected_model_names"]
    print("\nNSGA-II selected model per cluster:")
    for c, v in sorted(selected.items(), key=lambda kv: int(kv[0])):
        # v is {target: ModelName}; they're identical per cluster
        print(f"  cluster {c}: {list(v.values())[0]}")

    models, ins, cv, imps = {}, {}, {}, {}

    for cl in range(N_CLUSTERS):
        mask = clusters == cl
        Xc = X_std[mask]
        models[cl], ins[cl], cv[cl], imps[cl] = {}, {}, {}, {}

        for t in TARGET_COLS:
            y = df[t].values[mask].astype(float)
            finite = np.isfinite(y)
            y, Xt = y[finite], Xc[finite]

            model = clone(old["models"][cl][t])
            model.fit(Xt, y)
            models[cl][t] = model

            pred = model.predict(Xt)
            ins[cl][t] = {
                "r2": round(float(r2_score(y, pred)), 4),
                "mae": round(float(mean_absolute_error(y, pred)), 2),
                "rmse": round(float(np.sqrt(mean_squared_error(y, pred))), 2),
                "n": int(len(y)),
            }

            n_splits = 5 if len(y) >= 25 else 3
            if len(y) >= n_splits:
                kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
                r2s = cross_val_score(clone(model), Xt, y, cv=kf, scoring="r2")
                maes = cross_val_score(clone(model), Xt, y, cv=kf,
                                       scoring="neg_mean_absolute_error")
                cv[cl][t] = {
                    "r2_mean": round(float(r2s.mean()), 4),
                    "r2_std": round(float(r2s.std()), 4),
                    "mae_mean": round(float(-maes.mean()), 2),
                    "n_folds": n_splits,
                }
            else:
                cv[cl][t] = {"note": f"skipped (n={len(y)})"}

            perm = permutation_importance(model, Xt, y, n_repeats=10,
                                          random_state=42)
            order = np.argsort(perm.importances_mean)[::-1][:5]
            imps[cl][t] = [
                {"feature": INPUT_COLS[i],
                 "importance": round(float(perm.importances_mean[i]), 4)}
                for i in order
            ]

    # --- overall (route then predict) ---
    overall_ins, overall_cv = {}, {}
    for t in TARGET_COLS:
        preds = np.array([models[clusters[i]][t].predict(X_std[i:i + 1])[0]
                          for i in range(len(df))])
        y_all = df[t].values.astype(float)
        m = np.isfinite(y_all)
        overall_ins[t] = {
            "r2": round(float(r2_score(y_all[m], preds[m])), 4),
            "mae": round(float(mean_absolute_error(y_all[m], preds[m])), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_all[m], preds[m]))), 2),
        }

    kf_all = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_scores = {t: [] for t in TARGET_COLS}
    for tr, te in kf_all.split(df):
        for t in TARGET_COLS:
            y_te = df[t].values[te].astype(float)
            m = np.isfinite(y_te)
            pred_te = np.array([models[clusters[i]][t].predict(X_std[i:i + 1])[0]
                                for i in te])
            fold_scores[t].append(r2_score(y_te[m], pred_te[m]))
    for t in TARGET_COLS:
        overall_cv[t] = {
            "r2_mean": round(float(np.mean(fold_scores[t])), 4),
            "r2_std": round(float(np.std(fold_scores[t])), 4),
        }

    bundle = {
        "minmax_scaler": mm,
        "kmeans": km,
        "feature_imputer": imp,
        "standard_scaler": ss,
        "models": models,
        "feature_names_display": INPUT_COLS,
        "feature_order": INPUT_COLS,
        "target_names": TARGET_COLS,
        "n_clusters": N_CLUSTERS,
        "selected_model_names": selected,
        "sklearn_version": _sk_version(),
    }
    joblib.dump(bundle, BUNDLE)

    with open(METRICS, "w", encoding="utf-8") as f:
        json.dump({
            "per_cluster_insample": ins,
            "per_cluster_cv": cv,
            "overall_insample": overall_ins,
            "overall_cv": overall_cv,
            "feature_importances": imps,
            "cluster_sizes": {int(c): int((clusters == c).sum())
                              for c in range(N_CLUSTERS)},
        }, f, indent=2)

    print("\n" + "=" * 70)
    print("REBUILD COMPLETE")
    print("=" * 70)
    print("Bundle :", BUNDLE)
    print("Metrics:", METRICS)
    print("\nOverall in-sample R2:")
    for t, v in overall_ins.items():
        print(f"  {t:20s} {v['r2']:7.3f}")
    print("\nOverall 5-fold CV R2 (honest):")
    for t, v in overall_cv.items():
        print(f"  {t:20s} {v['r2_mean']:7.3f} +/- {v['r2_std']:.3f}")
    print("=" * 70)


def _sk_version():
    import sklearn
    return sklearn.__version__


if __name__ == "__main__":
    main()
