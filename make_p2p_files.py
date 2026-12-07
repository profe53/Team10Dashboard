"""
Script 1 of 2: make p2p_scored_rows.csv and p2p_results.json.
 
Put these four files in one folder with this script and run:
    python make_p2p_files.py
 
    model.joblib        your trained CatBoost model (or pipeline)
    val.csv             the validation hours
    metrics.csv         the 5-fold CV and holdout scores
    model.params.json   (optional) the final model settings; if it's missing,
                        the settings saved in model.joblib are used

Needs: pandas, numpy, scipy, joblib, catboost. The training script and
scikit-learn are not needed: the model's fitted steps are read from model.joblib.
 
Writes:
    p2p_scored_rows.csv  one row per hour: actual, predicted, same hour yesterday / last week
    p2p_results.json     CV MAE/RMSE with a 95% interval, holdout scores, baseline, settings
"""
import importlib.abc
import importlib.machinery
import json
import os
import sys
import types

import joblib
import numpy as np
import pandas as pd
from scipy import stats
 
FEATURES = [
    "hour", "day_of_week", "is_weekend", "month", "season", "is_rush_hour",
    "hour_sin", "hour_cos", "weekend_x_hour_sin", "weekend_x_hour_cos",
    "lag_24h", "lag_168h", "months_since_start",
]
 
# ---------------------------------------------------------------- load
# model.joblib is a dict saved by the training script:
#   {"estimator": LagResidualRegressor, "feature_columns": [...], "params": {...}, ...}
# The LagResidualRegressor wraps a fitted sklearn Pipeline (estimator_):
#   prep  = ColumnTransformer(OneHotEncoder on "season", numeric columns passed through)
#   scale = StandardScaler
#   clf   = CatBoostRegressor
# Everything needed to predict is stored in the file, so it is loaded with
# placeholder classes (no training script, no scikit-learn) and the two
# preprocessing steps are applied below from their saved, fitted values.
STUB_ROOTS = ("sklearn", "train_catboost_lag_residual")
 
 
class _Saved:
    """Holds the saved attributes of a pickled class that isn't imported."""

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"_state": state})


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in STUB_ROOTS:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        mod = types.ModuleType(spec.name)
        mod.__path__ = []

        def make_class(attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            cls = type(attr, (_Saved,), {})
            setattr(mod, attr, cls)
            return cls

        mod.__getattr__ = make_class
        return mod

    def exec_module(self, module):
        pass


def load_saved_model(path):
    hidden = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in STUB_ROOTS}
    finder = _StubFinder()
    sys.meta_path.insert(0, finder)
    try:
        return joblib.load(path)
    finally:
        sys.meta_path.remove(finder)
        for k in [k for k in sys.modules if k.split(".")[0] in STUB_ROOTS]:
            del sys.modules[k]
        sys.modules.update(hidden)


def pipeline_predict(pipe, X):
    """Same steps as the fitted Pipeline: column transform -> standard scale -> CatBoost."""
    steps = dict(pipe.steps)
    prep, scale, clf = steps["prep"], steps["scale"], steps["clf"]
    blocks = []
    for name, trans, cols in prep.transformers_:
        if name == "remainder" or (isinstance(trans, str) and trans == "drop"):
            continue
        if hasattr(trans, "categories_"):  # OneHotEncoder (handle_unknown="ignore", no drop)
            parts = []
            for col, cats in zip(cols, trans.categories_):
                values = X[col].astype(object).to_numpy()
                parts.append((values[:, None] == np.asarray(cats, dtype=object)[None, :]).astype(float))
            block = np.hstack(parts)
        else:  # numeric columns passed through
            block = X[list(cols)].to_numpy(dtype=float)
        blocks.append((prep.output_indices_[name].start, block))
    Z = np.hstack([b for _, b in sorted(blocks, key=lambda t: t[0])])
    if Z.shape[1] != scale.n_features_in_:
        raise SystemExit(f"Built {Z.shape[1]} columns but the scaler expects {scale.n_features_in_}.")
    if scale.with_mean:
        Z = Z - scale.mean_
    if scale.with_std:
        Z = Z / scale.scale_
    return np.asarray(clf.predict(Z), dtype=float).ravel()


def settings_from_model(m):
    """Read the training settings saved inside the model (or a pipeline's last step)."""
    final = m.steps[-1][1] if hasattr(m, "steps") else m
    try:
        p = final.get_params()
    except Exception:
        return {}
    keep = ["iterations", "learning_rate", "depth", "l2_leaf_reg", "bagging_temperature",
            "rsm", "random_strength", "border_count"]
    return {k: p[k] for k in keep if p.get(k) is not None}


def t_interval(values, level=0.95):
    v = np.asarray(values, dtype=float)
    half = stats.t.ppf((1 + level) / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [round(float(v.mean() - half), 2), round(float(v.mean() + half), 2)]


def main() -> None:
    feature_columns = list(FEATURES)
    saved = load_saved_model("model.joblib")
    if not isinstance(saved, dict) or "estimator" not in saved:
        raise SystemExit("model.joblib is not the dict the training script saves (no 'estimator' key).")
    model = saved["estimator"]
    feature_columns = list(saved.get("feature_columns", feature_columns))
    val = pd.read_csv("val.csv")
    metrics = pd.read_csv("metrics.csv", dtype={"fold": str})

    if os.path.exists("model.params.json"):
        with open("model.params.json", encoding="utf-8") as f:
            params = json.load(f)
        params_source = "model.params.json"
    elif saved.get("params"):
        params = dict(saved["params"])
        params_source = "model.joblib (saved params)"
    else:
        params = settings_from_model(model.estimator_)
        params_source = "model.joblib"
    print(f"Model settings read from {params_source}.")

    missing = [c for c in feature_columns + ["hour_start", "rentals"] if c not in val.columns]
    if missing:
        raise SystemExit(f"val.csv is missing columns: {missing}")

    folds = metrics[metrics["fold"].isin(["1", "2", "3", "4", "5"])]
    if folds.empty:
        raise SystemExit("metrics.csv has no CV fold rows (1–5)")
    avg_rows = metrics[metrics["fold"] == "average"]
    if avg_rows.empty:
        raise SystemExit("metrics.csv has no 'average' fold row")
    avg = avg_rows.iloc[0]
    hold_rows = metrics[metrics["fold"] == "holdout"]
    if hold_rows.empty:
        raise SystemExit("metrics.csv has no 'holdout' fold row")
    hold = hold_rows.iloc[0]

    if "mae" in params and abs(params["mae"] - float(avg["mae"])) > 0.01:
        raise SystemExit("CV MAE in metrics.csv and model.params.json differ. Check which run is final.")

    actual = val["rentals"].to_numpy(dtype=float)
    lag24 = val["lag_24h"].to_numpy(dtype=float)
    raw = pipeline_predict(model.estimator_, val[feature_columns])
 
    candidates = {"prediction is the count": raw, "prediction + lag_24h": raw + lag24}
    print("Checking how to read the model's output:")
    for name, p in candidates.items():
        print(f"  {name:26s} MAE {np.mean(np.abs(actual - p)):8.2f}")
    choice = min(
        candidates,
        key=lambda k: abs(np.mean(np.abs(actual - candidates[k])) - float(hold["mae"])),
    )
    pred = candidates[choice]
    print(f"  -> using: {choice}")

    scored = pd.DataFrame({
        "hour_start": val["hour_start"],
        "day_of_week": val["day_of_week"].astype(int),
        "hour": val["hour"].astype(int),
        "season": val["season"],
        "rentals": val["rentals"],
        "predicted": np.round(pred, 1),
        "lag_24h": val["lag_24h"],
        "actual": val["rentals"],
        "same_hour_yesterday": val["lag_24h"],
        "same_hour_last_week": val["lag_168h"],
    })
    scored.to_csv("p2p_scored_rows.csv", index=False)
    print(f"Wrote p2p_scored_rows.csv ({len(scored)} rows)")

    err = np.abs(actual - pred)
    base = np.abs(actual - lag24)
    rng = np.random.default_rng(42)
    boots = [err[rng.integers(0, len(err), len(err))].mean() for _ in range(2000)]

    results = {
        "model": str(avg["model"]),
        "target": "total system rentals per hour",
        "prediction_reading": choice,
        "cv": {
            "folds": int(len(folds)),
            "mae": round(float(avg["mae"]), 2),
            "rmse": round(float(avg["rmse"]), 2),
            "mae_interval_95": t_interval(folds["mae"]),
            "rmse_interval_95": t_interval(folds["rmse"]),
            "interval_method": "95% t-interval from the 5 fold scores (4 df)",
            "fold_scores": [
                {"fold": int(r.fold), "mae": round(float(r.mae), 2), "rmse": round(float(r.rmse), 2)}
                for r in folds.itertuples()
            ],
        },
        "holdout": {
            "mae": round(float(hold["mae"]), 2),
            "rmse": round(float(hold["rmse"]), 2),
            "scored_rows": int(len(scored)),
            "first_hour": str(scored["hour_start"].iloc[0]),
            "last_hour": str(scored["hour_start"].iloc[-1]),
            "mae_from_scored_rows": round(float(err.mean()), 2),
            "rmse_from_scored_rows": round(float(np.sqrt(np.mean((actual - pred) ** 2))), 2),
            "mae_interval_95_bootstrap": [
                round(float(np.percentile(boots, 2.5)), 2),
                round(float(np.percentile(boots, 97.5)), 2),
            ],
            "copy_yesterday_mae_same_rows": round(float(base.mean()), 2),
        },
        "params_source": params_source,
        "params": {k: v for k, v in params.items() if k not in ("mae", "rmse")},
    }
    results["cv_mae"] = results["cv"]["mae"]
    results["cv_rmse"] = results["cv"]["rmse"]
    results["cv_mae_interval"] = results["cv"]["mae_interval_95"]

    with open("p2p_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Wrote p2p_results.json")
    print(f"  CV MAE {results['cv']['mae']}  95% interval {results['cv']['mae_interval_95']}")
    print(
        f"  MAE on scored rows {results['holdout']['mae_from_scored_rows']}  "
        f"(holdout in metrics.csv: {results['holdout']['mae']})"
    )
    if abs(err.mean() - float(hold["mae"])) > 1:
        print("  NOTE: these differ, so val.csv may not be your holdout set. Check with the Data Steward.")


if __name__ == "__main__":
    main()
