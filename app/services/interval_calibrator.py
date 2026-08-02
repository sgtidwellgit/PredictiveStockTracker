"""
Empirical calibration for prediction intervals.

Tracks the fraction of actual prices that land inside [lower_bound, upper_bound].
If actual coverage < target (e.g., 47% vs 80%), the bounds are too tight —
scale them out by target/actual.  Clamp the scale to [0.5, 3.0].

Calibration scales are computed lazily and cached per (model_type, horizon).
"""
from __future__ import annotations
import logging
import time
from sqlalchemy.orm import Session
from app.models.prediction import Prediction
from app.models.model_run import ModelRun

logger = logging.getLogger(__name__)

TARGET_COVERAGE = 0.80   # 80% CI target
MIN_SAMPLES     = 50     # don't calibrate until we have this many scored predictions
MAX_SCALE       = 3.0
MIN_SCALE       = 0.5

_CACHE: dict[tuple, tuple[float, float]] = {}  # (model, horizon) → (scale, ts)
_TTL  = 3600 * 6  # 6 hours


def get_scale(db: Session, model_type: str, horizon: str) -> float:
    """Return the calibration scale factor for bounds (1.0 = no adjustment)."""
    key = (model_type, horizon)
    now = time.time()
    if key in _CACHE and now - _CACHE[key][1] < _TTL:
        return _CACHE[key][0]

    scale = _compute_scale(db, model_type, horizon)
    _CACHE[key] = (scale, now)
    return scale


def apply(
    lower: float | None,
    upper: float | None,
    predicted: float,
    scale: float,
) -> tuple[float | None, float | None]:
    """Scale the bounds symmetrically around the predicted price."""
    if lower is None or upper is None or scale == 1.0:
        return lower, upper
    lower_range = predicted - lower
    upper_range = upper - predicted
    return (
        round(predicted - lower_range * scale, 4),
        round(predicted + upper_range * scale, 4),
    )


def record_coverage(db: Session, prediction_id: int, actual_price: float) -> None:
    """Mark actual_in_bounds on a Prediction row. Called by backtester."""
    pred = db.query(Prediction).filter(Prediction.id == prediction_id).first()
    if pred is None or pred.lower_bound is None or pred.upper_bound is None:
        return
    in_bounds = float(pred.lower_bound) <= actual_price <= float(pred.upper_bound)
    pred.actual_in_bounds = in_bounds
    if pred.actual_price is None:
        pred.actual_price = actual_price
    try:
        db.commit()
    except Exception:
        db.rollback()


# ── Internal ──────────────────────────────────────────────────────────────────

def _compute_scale(db: Session, model_type: str, horizon: str) -> float:
    rows = (
        db.query(Prediction)
        .join(ModelRun, Prediction.model_run_id == ModelRun.id)
        .filter(
            ModelRun.model_type  == model_type,
            ModelRun.horizon     == horizon,
            Prediction.actual_price.isnot(None),
            Prediction.lower_bound.isnot(None),
            Prediction.upper_bound.isnot(None),
        )
        .order_by(Prediction.predicted_at.desc())
        .limit(200)
        .all()
    )

    if len(rows) < MIN_SAMPLES:
        return 1.0

    in_bounds = sum(
        1 for p in rows
        if float(p.lower_bound) <= float(p.actual_price) <= float(p.upper_bound)
    )
    actual_coverage = in_bounds / len(rows)

    if actual_coverage < 0.01:
        return MAX_SCALE

    scale = TARGET_COVERAGE / actual_coverage
    return round(min(MAX_SCALE, max(MIN_SCALE, scale)), 3)
