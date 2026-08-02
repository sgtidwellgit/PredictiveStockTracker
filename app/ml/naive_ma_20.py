"""
Naive baseline: predict tomorrow = 20-day moving average.
Zero-parameter model.  Included in the ensemble to anchor the floor —
sophisticated models that trail the 20-day MA get weight-penalized.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train(df: pd.DataFrame, horizon_days: int, symbol: str) -> dict:
    close = df["close"].dropna()
    ma    = close.rolling(20).mean().dropna()

    if len(ma) <= horizon_days:
        return {"metrics": {"mae": 0.0, "rmse": 0.0, "r2": 0.0, "mape": 0.0}, "model_path": None}

    # Align: predict MA at t, compare to actual at t+horizon
    y_pred = ma.values[:-horizon_days]
    y_true = close.reindex(ma.index).values[horizon_days:]
    n = min(len(y_true), len(y_pred))
    y_true, y_pred = y_true[:n], y_pred[:n]

    # Drop NaN pairs
    mask   = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]

    if len(y_true) < 2:
        return {"metrics": {"mae": 0.0, "rmse": 0.0, "r2": 0.0, "mape": 0.0}, "model_path": None}

    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(mean_squared_error(y_true, y_pred) ** 0.5)
    r2   = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100)

    return {
        "metrics":    {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape},
        "model_path": None,
    }


def predict(df: pd.DataFrame, horizon_days: int, symbol: str) -> dict:
    close   = df["close"].dropna()
    ma      = float(close.rolling(20).mean().iloc[-1])
    current = float(close.iloc[-1])
    daily_std = float(close.pct_change().std())
    price_std = daily_std * ma * (horizon_days ** 0.5)

    return {
        "predicted_price": round(ma, 4),
        "lower_bound":     round(ma - 2 * price_std, 4),
        "upper_bound":     round(ma + 2 * price_std, 4),
        "confidence":      0.40,
    }
