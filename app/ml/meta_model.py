"""
Meta-model stacking.

Trains a LightGBM regressor on the signal component scores + market context
to predict actual return_pct at the 5-day horizon.

Training data: JOIN daily_analysis_snapshot + signal_outcomes
  WHERE signal IN ('BUY','SELL') AND return_pct IS NOT NULL

The meta-model answers: "Given this combination of component scores and market
context, what return should we actually expect?" — not just "is the score ≥ 77?"

A high score + bad macro + rate_shock regime might historically predict lower
returns than a moderate score in a bull_trend regime. The meta-model captures
those interactions automatically as data accumulates.

Falls back to None (no prediction) until MIN_TRAINING_ROWS scored outcomes exist.
"""
from __future__ import annotations
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

MODELS_DIR    = Path("models_saved")
MIN_TRAINING_ROWS = 20
_META_PATH    = MODELS_DIR / "_meta_model.pkl"

_REGIME_MAP = {
    "bull_trend":      0,
    "bear_trend":      1,
    "high_volatility": 2,
    "low_volatility":  3,
    "sideways":        4,
    "rate_shock":      5,
    "earnings_week":   6,
    "unknown":         7,
}
_SIGNAL_MAP = {"BUY": 1, "SELL": -1}


def train_meta_model(db: Session) -> dict:
    """
    Query all scored signal outcomes joined with daily_analysis_snapshot
    and train a LightGBM meta-model on the component scores → return_pct.
    Saves the model to disk and returns stats.
    """
    from app.models.daily_snapshot import DailySnapshot
    from app.models.signal_outcome import SignalOutcome

    from sqlalchemy import text as _text
    rows = db.execute(_text("""
        SELECT
            s.score_price_magnitude,
            s.score_model_agreement,
            s.score_sentiment,
            s.score_technical,
            s.score_fundamental,
            s.score_macro,
            s.score_insider,
            s.score_market_intel,
            s.market_regime,
            s.data_quality_score,
            s.sentiment_score,
            s.signal,
            o.return_pct
        FROM daily_analysis_snapshot s
        JOIN signal_outcomes o ON (
            o.stock_id = s.stock_id
            AND abs(o.generated_at::date - s.run_date) <= 1
            AND o.actual_price_at_horizon IS NOT NULL
        )
        WHERE s.signal IN ('BUY', 'SELL')
          AND o.return_pct IS NOT NULL
    """)).fetchall()

    if len(rows) < MIN_TRAINING_ROWS:
        return {
            "status":       "skipped",
            "n_samples":    len(rows),
            "reason":       f"Need ≥ {MIN_TRAINING_ROWS} scored outcomes, have {len(rows)}",
        }

    X_rows, y_rows = [], []
    for r in rows:
        try:
            x = _build_feature_row(r)
            y = float(r.return_pct)
            X_rows.append(x)
            y_rows.append(y)
        except Exception:
            continue

    if len(X_rows) < MIN_TRAINING_ROWS:
        return {"status": "skipped", "n_samples": len(X_rows), "reason": "too many null features"}

    X = np.array(X_rows, dtype=np.float32)
    y = np.array(y_rows, dtype=np.float32)

    from lightgbm import LGBMRegressor
    model = LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        num_leaves=31,
        subsample=0.8,
        verbosity=-1,
    )
    split = int(len(X) * 0.8)
    model.fit(X[:split], y[:split], eval_set=[(X[split:], y[split:])],
              callbacks=[])

    preds = model.predict(X[split:])
    mae = float(np.mean(np.abs(preds - y[split:]))) if len(preds) else None

    MODELS_DIR.mkdir(exist_ok=True)
    with open(_META_PATH, "wb") as f:
        pickle.dump({"model": model}, f)

    logger.info("Meta-model trained on %d samples, MAE=%.3f", len(X), mae or 0)
    return {
        "status":    "trained",
        "n_samples": len(X),
        "mae":       round(mae, 4) if mae else None,
    }


def predict_meta(
    component_scores: dict,
    market_regime: str | None,
    sentiment_score: float | None,
    data_quality_score: float | None,
    signal: str = "BUY",
) -> dict | None:
    """
    Return a meta-model prediction or None if model not available.
    component_scores: dict with keys matching DailySnapshot score_ columns.
    """
    if not _META_PATH.exists():
        return None
    try:
        with open(_META_PATH, "rb") as f:
            saved = pickle.load(f)
        model = saved["model"]

        row = _SimpleRow(component_scores, market_regime, sentiment_score, data_quality_score, signal)
        x = np.array([_build_feature_row(row)], dtype=np.float32)
        pred_return = float(model.predict(x)[0])

        return {
            "predicted_return_pct": round(pred_return, 3),
            "meta_direction":       "UP" if pred_return > 0 else "DOWN",
        }
    except Exception as e:
        logger.debug("Meta-model prediction failed: %s", e)
        return None


# ── Internals ─────────────────────────────────────────────────────────────────

class _SimpleRow:
    """Adapter so _build_feature_row works with both SQLAlchemy rows and dicts."""
    def __init__(self, cs, regime, sentiment, dq, signal):
        self.score_price_magnitude = cs.get("price_magnitude", 0)
        self.score_model_agreement = cs.get("model_agreement", 0)
        self.score_sentiment       = cs.get("sentiment", 0)
        self.score_technical       = cs.get("technical", 0)
        self.score_fundamental     = cs.get("fundamental", 0)
        self.score_macro           = cs.get("macro", 0)
        self.score_insider         = cs.get("insider", 0)
        self.score_market_intel    = cs.get("market_intel", 0)
        self.market_regime         = regime
        self.data_quality_score    = dq
        self.sentiment_score       = sentiment
        self.signal                = signal


def _build_feature_row(r) -> list[float]:
    return [
        float(r.score_price_magnitude or 0) / 35.0,
        float(r.score_model_agreement  or 0) / 15.0,
        float(r.score_sentiment        or 0) / 20.0,
        float(r.score_technical        or 0) / 25.0,
        float(r.score_fundamental      or 0) / 11.0,
        float(r.score_macro            or 0) / 10.0,
        float(r.score_insider          or 0) / 8.0,
        float(r.score_market_intel     or 0) / 15.0,
        float(_REGIME_MAP.get(r.market_regime or "unknown", 7)),
        float(r.data_quality_score or 0.5),
        float(r.sentiment_score or 0.0),
        float(_SIGNAL_MAP.get(r.signal, 0)),
    ]
