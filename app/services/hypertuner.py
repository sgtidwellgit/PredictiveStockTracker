"""
Optuna hyperparameter tuning for XGBoost and LightGBM.

pip install optuna

Design choices:
- Objective: minimize MAPE across the last N walk-forward windows (true OOS)
- Uses fewer windows than full WF to keep each trial fast (~3 quick windows)
- Best params saved to models_saved/{symbol}_{model}_{horizon}d_params.json
- Models load these params at train time, falling back to defaults if absent
- Runs as a background thread (POST /api/predictions/tune/{symbol})

The walk-forward objective is important: a random train/test split can be gamed
by models that memorise recent volatility clusters. Sliding windows cannot.
"""
from __future__ import annotations
import json
import logging
import threading
import uuid
import time
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MODELS_DIR = Path("models_saved")

# In-process job tracking (survives only as long as server is running)
_TUNE_JOBS: dict[str, dict] = {}


# ── Public API ────────────────────────────────────────────────────────────────

def start_tune_job(
    df: pd.DataFrame,
    symbol: str,
    model_type: str,
    horizon_days: int,
    n_trials: int = 20,
) -> str:
    """
    Start a background Optuna tuning job. Returns job_id.
    model_type must be 'xgboost' or 'lightgbm'.
    """
    if model_type not in ("xgboost", "lightgbm"):
        raise ValueError(f"Tuning only supported for xgboost and lightgbm, got: {model_type}")

    job_id = uuid.uuid4().hex[:8]
    _TUNE_JOBS[job_id] = {
        "status":     "running",
        "model":      model_type,
        "symbol":     symbol,
        "horizon_days": horizon_days,
        "n_trials":   n_trials,
        "best_mape":  None,
        "best_params": None,
        "trials_done": 0,
        "started_at": time.time(),
        "error":      None,
    }
    thread = threading.Thread(
        target=_run_tune,
        args=(job_id, df, symbol, model_type, horizon_days, n_trials),
        daemon=True,
    )
    thread.start()
    return job_id


def get_tune_status(job_id: str) -> dict:
    return _TUNE_JOBS.get(job_id, {"status": "not_found"})


def get_best_params(symbol: str, model_type: str, horizon_days: int) -> dict:
    """Load saved best params for a model (empty dict if none saved yet)."""
    path = MODELS_DIR / f"{symbol}_{model_type}_{horizon_days}d_params.json"
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return {}


# ── Background worker ─────────────────────────────────────────────────────────

def _run_tune(
    job_id: str,
    df: pd.DataFrame,
    symbol: str,
    model_type: str,
    horizon_days: int,
    n_trials: int,
) -> None:
    try:
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            _TUNE_JOBS[job_id]["status"] = "error"
            _TUNE_JOBS[job_id]["error"]  = "optuna not installed — run: pip install optuna"
            return

        from app.ml.features import build_tabular_features

        feat_df = build_tabular_features(df, horizon_days=horizon_days).copy()
        feat_df["target"] = feat_df["close"].shift(-horizon_days)
        feat_df = feat_df.dropna()

        feature_cols = [c for c in feat_df.columns if c != "target"]
        X = feat_df[feature_cols].values
        y = feat_df["target"].values

        if len(X) < 120:
            _TUNE_JOBS[job_id]["status"] = "error"
            _TUNE_JOBS[job_id]["error"]  = "Insufficient data for tuning (need ≥ 120 rows)"
            return

        def objective(trial: "optuna.Trial") -> float:
            if model_type == "xgboost":
                params = _xgb_search_space(trial)
            else:
                params = _lgbm_search_space(trial)

            mapes = _wf_mape(X, y, model_type, params, n_windows=4)
            _TUNE_JOBS[job_id]["trials_done"] += 1
            return float(np.mean(mapes)) if mapes else 1e9

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        best = study.best_params
        best_mape = study.best_value

        MODELS_DIR.mkdir(exist_ok=True)
        out_path = MODELS_DIR / f"{symbol}_{model_type}_{horizon_days}d_params.json"
        out_path.write_text(json.dumps(best, indent=2))

        _TUNE_JOBS[job_id].update({
            "status":      "complete",
            "best_mape":   round(best_mape, 4),
            "best_params": best,
            "saved_to":    str(out_path),
        })
        logger.info("Tune job %s complete: %s MAPE=%.4f", job_id, model_type, best_mape)

    except Exception as exc:
        logger.exception("Tune job %s failed", job_id)
        _TUNE_JOBS[job_id]["status"] = "error"
        _TUNE_JOBS[job_id]["error"]  = f"{type(exc).__name__}: {exc}"


def _wf_mape(
    X: np.ndarray,
    y: np.ndarray,
    model_type: str,
    params: dict,
    n_windows: int = 4,
) -> list[float]:
    """Run a quick walk-forward over the last n_windows windows with given params."""
    window = 200
    step   = max(1, (len(X) - window) // n_windows)
    mapes  = []

    for start in range(max(0, len(X) - window - step * n_windows), len(X) - window, step):
        end   = start + window
        X_tr  = X[start:end]
        y_tr  = y[start:end]
        X_te  = X[end:end + step]
        y_te  = y[end:end + step]
        if len(X_te) == 0:
            continue
        try:
            y_pred = _train_predict(X_tr, y_tr, X_te, model_type, params)
            denom  = np.abs(y_te) + 1e-8
            mapes.append(float(np.mean(np.abs((y_te - y_pred) / denom)) * 100))
        except Exception:
            pass

    return mapes


def _train_predict(X_tr, y_tr, X_te, model_type: str, params: dict) -> np.ndarray:
    if model_type == "xgboost":
        from xgboost import XGBRegressor
        m = XGBRegressor(
            **params,
            eval_metric="rmse",
            device="cuda",
            verbosity=0,
            early_stopping_rounds=None,
        )
        m.fit(X_tr, y_tr)
        return m.predict(X_te)
    else:
        from lightgbm import LGBMRegressor
        m = LGBMRegressor(**params, verbosity=-1)
        m.fit(X_tr, y_tr)
        return m.predict(X_te)


def _xgb_search_space(trial) -> dict:
    return {
        "n_estimators":    trial.suggest_int("n_estimators", 100, 800),
        "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth":       trial.suggest_int("max_depth", 3, 9),
        "subsample":       trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight":trial.suggest_int("min_child_weight", 1, 10),
        "gamma":           trial.suggest_float("gamma", 0, 2.0),
    }


def _lgbm_search_space(trial) -> dict:
    return {
        "n_estimators":    trial.suggest_int("n_estimators", 200, 2000),
        "learning_rate":   trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
        "max_depth":       trial.suggest_int("max_depth", 4, 10),
        "num_leaves":      trial.suggest_int("num_leaves", 20, 150),
        "subsample":       trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":       trial.suggest_float("reg_alpha", 0.0, 1.0),
        "reg_lambda":      trial.suggest_float("reg_lambda", 0.0, 1.0),
        "min_child_samples":trial.suggest_int("min_child_samples", 5, 50),
    }
