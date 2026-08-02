"""
Compute per-model ensemble weights from recent performance.

Primary signal  : inverse-MAE from training runs (lower error → higher weight).
Secondary boost : walk-forward direction accuracy (truly out-of-sample).
Regime boost    : 1.5x multiplier for ModelRun rows trained in the current regime.
                  This lets the ensemble lean on models that performed well in
                  conditions similar to today's market, not just global averages.

Combined score = (1 / mean_MAE) × wf_direction_accuracy² × regime_multiplier
Falls back to equal weights when fewer than MIN_RUNS runs exist per model.
"""
from __future__ import annotations
import logging
from sqlalchemy.orm import Session
from app.models.model_run import ModelRun

logger = logging.getLogger(__name__)

_WINDOW  = 20   # most recent N training runs per model
MIN_RUNS = 3    # runs needed before deviating from equal weights
_REGIME_BOOST = 1.5   # multiplier for regime-matched runs

_ALL_MODELS = [
    "linear", "lstm", "xgboost", "transformer",
    "cnn_lstm", "lightgbm", "naive_last_close", "naive_ma_20",
]


def get_weights(
    db: Session,
    stock_id: int,
    horizon_name: str,
    current_regime: str | None = None,
) -> dict[str, float]:
    """
    Returns model_name → weight dict (values sum to 1.0).
    Blends inverse-MAE × WF-direction-accuracy × regime-boost.
    """
    rows = (
        db.query(ModelRun)
        .filter(
            ModelRun.stock_id == stock_id,
            ModelRun.horizon  == horizon_name,
            ModelRun.mae.isnot(None),
        )
        .order_by(ModelRun.trained_at.desc())
        .limit(_WINDOW * len(_ALL_MODELS))
        .all()
    )

    seen_mae:  dict[str, list[float]] = {m: [] for m in _ALL_MODELS}
    best_wf:   dict[str, float]       = {}
    regime_hit: dict[str, bool]       = {}   # model → any regime-matched run?

    for row in rows:
        name = row.model_type
        if name not in seen_mae:
            continue
        if len(seen_mae[name]) < _WINDOW:
            seen_mae[name].append(float(row.mae))
        if row.wf_direction_accuracy is not None:
            wf = float(row.wf_direction_accuracy)
            if wf > best_wf.get(name, 0.0):
                best_wf[name] = wf
        if current_regime and row.market_regime == current_regime:
            regime_hit[name] = True

    mean_maes: dict[str, float] = {}
    for name, maes in seen_mae.items():
        if len(maes) >= MIN_RUNS:
            mean_maes[name] = sum(maes) / len(maes)

    if not mean_maes:
        return _equal_weights()

    eps = 1e-6
    scores: dict[str, float] = {m: 1.0 / (v + eps) for m, v in mean_maes.items()}

    for name in list(scores.keys()):
        wf_acc = best_wf.get(name, 0.5)
        scores[name] *= wf_acc ** 2
        if regime_hit.get(name, False):
            scores[name] *= _REGIME_BOOST

    total = sum(scores.values())
    weights = {m: v / total for m, v in scores.items()}

    min_w = min(weights.values()) * 0.5
    for name in _ALL_MODELS:
        if name not in weights:
            weights[name] = min_w

    total = sum(weights.values())
    return {m: round(v / total, 6) for m, v in weights.items()}


def _equal_weights() -> dict[str, float]:
    w = round(1.0 / len(_ALL_MODELS), 6)
    return {m: w for m in _ALL_MODELS}


def weights_to_display(
    weights: dict[str, float],
    current_regime: str | None = None,
) -> list[dict]:
    """For the API / UI: sort by weight descending, format nicely."""
    return sorted(
        [{"model": m, "weight": round(w * 100, 1)} for m, w in weights.items()],
        key=lambda x: -x["weight"],
    )
