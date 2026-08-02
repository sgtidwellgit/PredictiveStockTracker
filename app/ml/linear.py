import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.ml.features import build_tabular_features

MODELS_DIR = Path("models_saved")


def train(df: pd.DataFrame, horizon_days: int, symbol: str) -> dict:
    feat = build_tabular_features(df, horizon_days=horizon_days).copy()
    feat["target"] = feat["close"].shift(-horizon_days)
    feat = feat.dropna()

    feature_cols = [c for c in feat.columns if c != "target"]
    X = feat[feature_cols].values
    y = feat["target"].values

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    pipeline = Pipeline([
        ("poly",   PolynomialFeatures(degree=2, include_bias=False)),
        ("scaler", StandardScaler()),
        ("model",  Ridge(alpha=1.0)),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    denom  = np.abs(y_test) + 1e-8
    metrics = {
        "mae":  float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2":   float(r2_score(y_test, y_pred)),
        "mape": float(np.mean(np.abs((y_test - y_pred) / denom)) * 100),
    }

    path = MODELS_DIR / f"{symbol}_linear_{horizon_days}d.pkl"
    MODELS_DIR.mkdir(exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"pipeline": pipeline, "feature_cols": feature_cols}, f)

    return {"metrics": metrics, "model_path": str(path)}


def predict(df: pd.DataFrame, horizon_days: int, symbol: str) -> dict:
    path = MODELS_DIR / f"{symbol}_linear_{horizon_days}d.pkl"
    if not path.exists():
        raise FileNotFoundError(f"No trained linear model for {symbol} at {horizon_days}d")

    with open(path, "rb") as f:
        saved = pickle.load(f)

    # Support both old pkl format (just pipeline) and new format (dict)
    if isinstance(saved, dict):
        pipeline    = saved["pipeline"]
        feature_cols = saved.get("feature_cols")
    else:
        pipeline    = saved
        feature_cols = None

    feat = build_tabular_features(df, horizon_days=horizon_days)
    if feat.empty:
        raise ValueError("Not enough data to generate features")

    # Match feature columns to what the pipeline was trained on
    if feature_cols is not None:
        for c in feature_cols:
            if c not in feat.columns:
                feat[c] = 0.0
        feat = feat[feature_cols]
    else:
        expected = pipeline.named_steps["poly"].n_features_in_
        actual   = feat.shape[1]
        if actual > expected:
            feat = feat.iloc[:, :expected]
        elif actual < expected:
            for i in range(expected - actual):
                feat[f"_pad_{i}"] = 0.0

    last      = feat.values[-1:]
    predicted = float(pipeline.predict(last)[0])
    current   = float(df["close"].iloc[-1])

    all_preds = pipeline.predict(feat.values)
    close_col = feat.iloc[:, 0].values if feature_cols is None else feat["close"].values
    residuals = close_col - all_preds
    std       = float(np.std(residuals))

    return {
        "predicted_price": round(predicted, 4),
        "lower_bound":     round(predicted - 1.96 * std, 4),
        "upper_bound":     round(predicted + 1.96 * std, 4),
        "confidence":      round(max(0.0, min(1.0, 1 - std / max(current, 1e-8))), 4),
    }
