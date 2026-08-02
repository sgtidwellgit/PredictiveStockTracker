"""
LightGBM model — gradient boosted trees optimised for financial tabular data.
GPU support requires a custom-compiled LightGBM; falls back to CPU transparently.
"""

import json
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.ml.features import build_tabular_features

MODELS_DIR = Path("models_saved")

_DEFAULT_PARAMS = dict(
    n_estimators=1500,
    learning_rate=0.02,
    max_depth=7,
    num_leaves=63,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    min_child_samples=20,
    verbosity=-1,
)


def _load_tune_params(symbol: str, horizon_days: int) -> dict:
    path = MODELS_DIR / f"{symbol}_lightgbm_{horizon_days}d_params.json"
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return {}


def _make_model(extra_params: dict) -> LGBMRegressor:
    params = {**_DEFAULT_PARAMS, **extra_params}
    try:
        m = LGBMRegressor(**params, device="cuda")
        m.fit(np.zeros((5, 3)), np.zeros(5))
        return LGBMRegressor(**params, device="cuda")
    except Exception:
        return LGBMRegressor(**params)


def train(df: pd.DataFrame, horizon_days: int, symbol: str) -> dict:
    feat = build_tabular_features(df, horizon_days=horizon_days).copy()
    feat["target"] = feat["close"].shift(-horizon_days)
    feat = feat.dropna()

    feature_names = [c for c in feat.columns if c != "target"]
    X, y  = feat[feature_names].values, feat["target"].values
    split = int(len(X) * 0.8)

    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    tune_params = _load_tune_params(symbol, horizon_days)
    model = _make_model(tune_params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_te, y_te)],
        callbacks=[early_stopping(50, verbose=False), log_evaluation(-1)],
    )

    y_pred = model.predict(X_te)
    denom  = np.abs(y_te) + 1e-8
    metrics = {
        "mae":  float(mean_absolute_error(y_te, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_te, y_pred))),
        "r2":   float(r2_score(y_te, y_pred)),
        "mape": float(np.mean(np.abs((y_te - y_pred) / denom)) * 100),
    }

    path = MODELS_DIR / f"{symbol}_lightgbm_{horizon_days}d.pkl"
    MODELS_DIR.mkdir(exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"model": model, "feature_names": feature_names}, f)

    importances = model.feature_importances_.tolist()
    importance_dict = dict(zip(feature_names, importances))
    top_features = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:10])

    return {
        "metrics":          metrics,
        "model_path":       str(path),
        "top_features":     top_features,
        "feature_importance_json": importance_dict,
    }


def predict(df: pd.DataFrame, horizon_days: int, symbol: str) -> dict:
    path = MODELS_DIR / f"{symbol}_lightgbm_{horizon_days}d.pkl"
    if not path.exists():
        raise FileNotFoundError(f"No trained LightGBM for {symbol} {horizon_days}d")

    with open(path, "rb") as f:
        saved = pickle.load(f)

    model: LGBMRegressor = saved["model"]
    feature_names: list  = saved["feature_names"]

    feat = build_tabular_features(df, horizon_days=horizon_days)
    if feat.empty:
        raise ValueError("Not enough data to build features")

    for c in feature_names:
        if c not in feat.columns:
            feat[c] = 0.0

    last      = feat[feature_names].iloc[[-1]].values
    predicted = float(model.predict(last)[0])
    current   = float(df["close"].iloc[-1])

    all_preds = model.predict(feat[feature_names].values)
    std       = float(np.std(np.abs(feat["close"].values - all_preds)))

    return {
        "predicted_price": round(predicted, 4),
        "lower_bound":     round(predicted - 1.96 * std, 4),
        "upper_bound":     round(predicted + 1.96 * std, 4),
        "confidence":      round(max(0.0, min(1.0, 1 - std / max(current, 1e-8))), 4),
    }
