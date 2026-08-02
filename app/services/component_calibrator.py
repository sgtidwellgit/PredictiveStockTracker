"""
Component weight calibration.

Analyzes all historical daily snapshots to determine which of the 8 signal
components are most predictive of correct directional signals.

Uses daily_analysis_snapshot + stock_prices directly (5-trading-day horizon),
since signal_outcomes only retains the latest signal per stock.

Components with strong correlation → correct outcome get boosted (up to 2.0×).
Components with no/negative correlation get reduced (down to 0.3×).
Weights are normalized so mean = 1.0, preserving the 77-point threshold.
Falls back to all-1.0 defaults until MIN_OUTCOMES resolved snapshots exist.
"""
from __future__ import annotations
import logging
import time

from sqlalchemy.orm import Session
from sqlalchemy import text

logger = logging.getLogger(__name__)

MIN_OUTCOMES = 20

DEFAULT_WEIGHTS: dict[str, float] = {
    "price_magnitude": 1.0,
    "model_agreement": 1.0,
    "sentiment":       1.0,
    "technical":       1.0,
    "fundamental":     1.0,
    "macro":           1.0,
    "insider":         1.0,
    "market_intel":    1.0,
}

_CACHE: dict = {}
_TTL = 3600 * 12   # recompute twice per day


def get_weights(db: Session) -> dict[str, float]:
    """Return calibrated multipliers (cached 12h). Falls back to all-1.0."""
    now = time.time()
    if "weights" in _CACHE and now - _CACHE.get("ts", 0) < _TTL:
        return _CACHE["weights"]
    weights = _compute(db)
    _CACHE["weights"] = weights
    _CACHE["ts"] = now
    return weights


def invalidate_cache() -> None:
    _CACHE.clear()


def recalibrate(db: Session) -> dict:
    """Force recompute, persist to DB, and return stats."""
    invalidate_cache()
    weights = _compute(db)

    try:
        from app.models.component_weights import ComponentWeights
        row = ComponentWeights(weights=weights, n_samples=_CACHE.get("n_samples", 0))
        db.add(row)
        db.commit()
        logger.info("Component weights saved: %s", weights)
    except Exception as e:
        logger.warning("Failed to save component weights: %s", e)
        try:
            db.rollback()
        except Exception:
            pass

    return {"weights": weights, "n_samples": _CACHE.get("n_samples", 0)}


def get_resolved_outcomes(db: Session) -> list[dict]:
    """
    Pull all daily snapshots where a 5-trading-day actual price is available.
    Returns list of dicts with component scores + signal + actual return.
    Uses stock_prices directly instead of signal_outcomes (which only stores latest).
    """
    try:
        rows = db.execute(text("""
            SELECT
                s.score_price_magnitude,
                s.score_model_agreement,
                s.score_sentiment,
                s.score_technical,
                s.score_fundamental,
                s.score_macro,
                s.score_insider,
                s.score_market_intel,
                s.signal,
                s.current_price,
                s.run_date,
                s.symbol,
                (
                    SELECT sp.close
                    FROM stock_prices sp
                    JOIN stocks st ON st.id = sp.stock_id
                    WHERE st.symbol = s.symbol
                      AND sp.price_date > s.run_date
                    ORDER BY sp.price_date
                    OFFSET 4 LIMIT 1
                ) AS actual_5d_close
            FROM daily_analysis_snapshot s
            WHERE s.signal IN ('BUY', 'SELL')
              AND s.current_price IS NOT NULL
            ORDER BY s.run_date, s.symbol
        """)).fetchall()

        results = []
        for r in rows:
            if r.actual_5d_close is None or r.current_price is None:
                continue
            entry  = float(r.current_price)
            actual = float(r.actual_5d_close)
            if entry == 0:
                continue
            return_pct = (actual - entry) / entry * 100
            was_correct = 1 if (r.signal == "BUY" and return_pct > 0) \
                             or (r.signal == "SELL" and return_pct < 0) else 0
            results.append({
                "symbol":          r.symbol,
                "run_date":        str(r.run_date),
                "signal":          r.signal,
                "return_pct":      round(return_pct, 4),
                "was_correct":     was_correct,
                "price_magnitude": float(r.score_price_magnitude or 0),
                "model_agreement": float(r.score_model_agreement or 0),
                "sentiment":       float(r.score_sentiment or 0),
                "technical":       float(r.score_technical or 0),
                "fundamental":     float(r.score_fundamental or 0),
                "macro":           float(r.score_macro or 0),
                "insider":         float(r.score_insider or 0),
                "market_intel":    float(r.score_market_intel or 0),
            })
        return results
    except Exception as e:
        logger.warning("get_resolved_outcomes failed: %s", e)
        return []


def _compute(db: Session) -> dict[str, float]:
    """Compute calibrated weights from resolved snapshots."""
    try:
        import numpy as np

        outcomes = get_resolved_outcomes(db)
        _CACHE["n_samples"] = len(outcomes)

        if len(outcomes) < MIN_OUTCOMES:
            return dict(DEFAULT_WEIGHTS)

        wc = np.array([o["was_correct"] for o in outcomes], dtype=np.float64)
        max_vals = {
            "price_magnitude": 35.0,
            "model_agreement": 15.0,
            "sentiment":       20.0,
            "technical":       25.0,
            "fundamental":     11.0,
            "macro":           10.0,
            "insider":          8.0,
            "market_intel":    15.0,
        }

        raw_weights: dict[str, float] = {}
        for k, max_v in max_vals.items():
            vals = np.array([o[k] / max_v for o in outcomes], dtype=np.float64)
            if vals.std() < 1e-9:
                raw_weights[k] = 1.0
                continue
            corr = float(np.corrcoef(vals, wc)[0, 1])
            if not (-1 <= corr <= 1):
                corr = 0.0
            # Map correlation [-1, 1] → multiplier [0.3, 2.0]
            raw_weights[k] = round(max(0.3, min(2.0, 1.0 + corr * 1.0)), 4)

        # Normalize so mean = 1.0 — preserves the 77-pt threshold
        mean_w = sum(raw_weights.values()) / len(raw_weights)
        if mean_w > 0:
            return {k: round(v / mean_w, 4) for k, v in raw_weights.items()}
        return dict(DEFAULT_WEIGHTS)

    except Exception as e:
        logger.warning("Component calibration failed, using defaults: %s", e)
        return dict(DEFAULT_WEIGHTS)
