"""
Walk-Forward Validation.
Avoids look-ahead bias by training only on data available at each point in time,
then evaluating on the immediately following window.

Train Jan–Jun → test Jul
Train Feb–Jul → test Aug
...

Fast models (linear, xgboost, lightgbm) run automatically after each analysis.
Deep models (lstm, transformer, cnn_lstm) are expensive and run only on demand
via start_deep_wf_job() — triggered manually from the UI (weekend button).
"""
from __future__ import annotations
import logging
import threading
import time
import uuid

import pandas as pd

logger = logging.getLogger(__name__)

WINDOW_DAYS = 252    # ~1 year training window
STEP_DAYS   = 21     # ~1 month step between windows
MIN_TRAIN   = 120    # skip windows with fewer rows

# Deep WF uses a wider step to reduce number of windows (still OOS)
DEEP_STEP_DAYS = 42  # ~2 months — 3-4x fewer windows than fast WF

# In-process job tracking
_DEEP_WF_JOBS: dict[str, dict] = {}


# ── Core validation ───────────────────────────────────────────────────────────

def validate(
    df: pd.DataFrame,
    model,
    horizon_days: int,
    symbol: str,
    window_days: int = WINDOW_DAYS,
    step_days:   int = STEP_DAYS,
) -> dict:
    """
    Run walk-forward validation for one model/horizon combination.
    df must be sorted ascending by date with a 'close' column.
    Returns aggregate stats + per-window details.
    """
    results = []
    n = len(df)

    for start in range(0, n - window_days - horizon_days, step_days):
        end        = start + window_days
        train_df   = df.iloc[start:end].copy()
        test_df    = df.iloc[end:end + horizon_days].copy()

        if len(train_df) < MIN_TRAIN or test_df.empty:
            continue

        try:
            tag = f"{symbol}_wf_{start}"
            model.train(train_df, horizon_days, tag)
            pred = model.predict(train_df, horizon_days, tag)
        except Exception as e:
            logger.debug("WF window %d failed: %s", start, e)
            continue

        predicted   = pred.get("predicted_price")
        if predicted is None:
            continue

        actual      = float(test_df["close"].iloc[-1])
        last_close  = float(train_df["close"].iloc[-1])
        pct_err     = abs(actual - predicted) / actual * 100 if actual else 0
        dir_correct = (predicted > last_close) == (actual > last_close)

        results.append({
            "window_start":    str(df.index[start].date() if hasattr(df.index[start], "date") else df.index[start]),
            "window_end":      str(df.index[end - 1].date() if hasattr(df.index[end - 1], "date") else df.index[end - 1]),
            "actual_price":    round(actual, 4),
            "predicted_price": round(predicted, 4),
            "pct_error":       round(pct_err, 3),
            "direction_correct": dir_correct,
        })

    if not results:
        return {"n_windows": 0, "error": "insufficient data for walk-forward validation"}

    n_win   = len(results)
    mae     = sum(abs(r["actual_price"] - r["predicted_price"]) for r in results) / n_win
    mape    = sum(r["pct_error"] for r in results) / n_win
    dir_acc = sum(r["direction_correct"] for r in results) / n_win

    return {
        "n_windows":          n_win,
        "mae":                round(mae, 4),
        "mape":               round(mape, 3),
        "direction_accuracy": round(dir_acc, 3),
        "windows":            results,
    }


def validate_all_models(
    df: pd.DataFrame,
    models: dict,
    horizon_days: int,
    symbol: str,
) -> dict:
    """Validate all provided models and return a comparison dict."""
    out = {}
    for name, model in models.items():
        logger.info("Walk-forward: %s horizon=%dd ...", name, horizon_days)
        out[name] = validate(df, model, horizon_days, symbol)
    return out


# ── Deep model WF (background thread, manual trigger) ────────────────────────

def start_deep_wf_job(
    db_factory,       # callable → Session (e.g. SessionLocal)
    stock_id: int,
    df: pd.DataFrame,
    symbol: str,
    horizon_days: int = 5,
) -> str:
    """
    Kick off a background walk-forward validation for deep models
    (LSTM, Transformer, CNN-LSTM). Returns a job_id to poll for status.

    Intended for Saturday/Sunday overnight runs — each model takes
    20–40 min per stock on the RTX 4090.
    """
    job_id = uuid.uuid4().hex[:8]
    _DEEP_WF_JOBS[job_id] = {
        "status":    "running",
        "symbol":    symbol,
        "horizon_days": horizon_days,
        "models":    {},
        "started_at": time.time(),
        "error":     None,
    }
    thread = threading.Thread(
        target=_run_deep_wf,
        args=(job_id, db_factory, stock_id, df, symbol, horizon_days),
        daemon=True,
    )
    thread.start()
    return job_id


def get_deep_wf_status(job_id: str) -> dict:
    return _DEEP_WF_JOBS.get(job_id, {"status": "not_found"})


def _run_deep_wf(
    job_id: str,
    db_factory,
    stock_id: int,
    df: pd.DataFrame,
    symbol: str,
    horizon_days: int,
) -> None:
    from app.ml import lstm, transformer, cnn_lstm
    from app.models.model_run import ModelRun

    deep_models = {
        "lstm":        lstm,
        "transformer": transformer,
        "cnn_lstm":    cnn_lstm,
    }

    for model_name, module in deep_models.items():
        _DEEP_WF_JOBS[job_id]["models"][model_name] = "running"
        try:
            result = validate(df, module, horizon_days, symbol, step_days=DEEP_STEP_DAYS)
            _DEEP_WF_JOBS[job_id]["models"][model_name] = result

            if result.get("n_windows", 0) > 0:
                try:
                    with db_factory() as db:
                        run = (
                            db.query(ModelRun)
                            .filter(
                                ModelRun.stock_id   == stock_id,
                                ModelRun.model_type == model_name,
                                ModelRun.horizon    == _days_to_horizon(horizon_days),
                                ModelRun.is_active  == True,
                            )
                            .order_by(ModelRun.trained_at.desc())
                            .first()
                        )
                        if run:
                            run.wf_direction_accuracy = result["direction_accuracy"]
                            run.wf_mape               = result["mape"]
                            run.wf_n_windows          = result["n_windows"]
                            db.commit()
                except Exception as db_err:
                    logger.warning("Deep WF DB update failed for %s: %s", model_name, db_err)

        except Exception as e:
            logger.warning("Deep WF failed for %s/%s: %s", model_name, symbol, e)
            _DEEP_WF_JOBS[job_id]["models"][model_name] = {"error": str(e)}

    elapsed = round(time.time() - _DEEP_WF_JOBS[job_id]["started_at"], 1)
    _DEEP_WF_JOBS[job_id]["status"]   = "complete"
    _DEEP_WF_JOBS[job_id]["elapsed_s"] = elapsed
    logger.info("Deep WF job %s complete in %.1fs", job_id, elapsed)


def _days_to_horizon(days: int) -> str:
    mapping = {1: "nextday", 5: "short", 21: "medium", 126: "long"}
    return mapping.get(days, "short")
