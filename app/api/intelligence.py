"""
Intelligence API — accuracy feedback, component weight calibration, model health.
Powers the Intelligence tab in the frontend.
"""
from __future__ import annotations
import logging
from pathlib import Path

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import text

from app.database import get_db

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/intelligence", tags=["intelligence"])


@router.get("/summary")
def get_summary(db: Session = Depends(get_db)):
    """All intelligence data in one payload for the frontend tab."""
    from app.services import component_calibrator
    from app.services.backtester import get_summary as bt_summary

    bt = bt_summary(db)
    weights = component_calibrator.get_weights(db)
    n_samples = component_calibrator._CACHE.get("n_samples", 0)

    return {
        "backtest_summary":       bt,
        "component_weights":      weights,
        "n_calibration_samples":  n_samples,
        "using_defaults":         n_samples < component_calibrator.MIN_OUTCOMES,
        "accuracy_trend":         _accuracy_trend(db),
        "component_stats":        _component_stats(db),
        "model_health":           _model_health(db),
        "meta_model_ready":       Path("models_saved/_meta_model.pkl").exists(),
    }


@router.get("/weights")
def get_weights(db: Session = Depends(get_db)):
    from app.services import component_calibrator
    return {
        "weights":    component_calibrator.get_weights(db),
        "n_samples":  component_calibrator._CACHE.get("n_samples", 0),
        "defaults":   component_calibrator.DEFAULT_WEIGHTS,
        "using_defaults": component_calibrator._CACHE.get("n_samples", 0) < component_calibrator.MIN_OUTCOMES,
    }


@router.post("/recalibrate")
def recalibrate(db: Session = Depends(get_db)):
    """Force recompute component weights from all available outcomes."""
    from app.services import component_calibrator
    result = component_calibrator.recalibrate(db)
    return {"status": "ok", **result}


@router.post("/retrain-meta")
def retrain_meta(db: Session = Depends(get_db)):
    """Force retrain the meta-model using all available scored outcomes."""
    from app.ml.meta_model import train_meta_model
    result = train_meta_model(db)
    return result


# ── Internal helpers ──────────────────────────────────────────────────────────

def _accuracy_trend(db: Session) -> list[dict]:
    """Accuracy % per run date, derived from daily_analysis_snapshot + stock_prices."""
    try:
        from app.services.component_calibrator import get_resolved_outcomes
        outcomes = get_resolved_outcomes(db)
        if not outcomes:
            return []

        from collections import defaultdict
        by_date: dict[str, dict] = defaultdict(lambda: {"n_scored": 0, "n_correct": 0, "returns": []})
        for o in outcomes:
            d = by_date[o["run_date"]]
            d["n_scored"] += 1
            d["n_correct"] += o["was_correct"]
            d["returns"].append(o["return_pct"])

        trend = []
        for dt in sorted(by_date.keys()):
            d = by_date[dt]
            n_scored  = d["n_scored"]
            n_correct = d["n_correct"]
            rets      = d["returns"]
            acc = round(n_correct / n_scored * 100, 1) if n_scored > 0 else None
            avg_ret = round(sum(rets) / len(rets), 3) if rets else None
            trend.append({
                "date":           dt,
                "n_scored":       n_scored,
                "n_correct":      n_correct,
                "accuracy_pct":   acc,
                "avg_return_pct": avg_ret,
            })
        return trend
    except Exception as e:
        logger.warning("Accuracy trend failed: %s", e)
        return []


def _component_stats(db: Session) -> list[dict]:
    """Per-component correlation with correct outcomes, using resolved snapshot data."""
    try:
        import numpy as np
        from app.services.component_calibrator import get_resolved_outcomes

        outcomes = get_resolved_outcomes(db)
        if not outcomes:
            return []

        wc = np.array([o["was_correct"] for o in outcomes], dtype=np.float64)

        specs = [
            ("price_magnitude", 35.0),
            ("model_agreement", 15.0),
            ("sentiment",       20.0),
            ("technical",       25.0),
            ("fundamental",     11.0),
            ("macro",           10.0),
            ("insider",          8.0),
            ("market_intel",    15.0),
        ]

        stats = []
        for name, max_val in specs:
            raw  = np.array([o[name] for o in outcomes], dtype=np.float64)
            norm = raw / max_val
            corr = float(np.corrcoef(norm, wc)[0, 1]) if norm.std() > 1e-9 else 0.0
            if not (-1 <= corr <= 1):
                corr = 0.0
            stats.append({
                "component":                name,
                "max_points":               max_val,
                "avg_score":                round(float(raw.mean()), 2),
                "avg_score_pct":            round(float(norm.mean()) * 100, 1),
                "correlation_with_correct": round(corr, 4),
                "n":                        len(outcomes),
            })

        return sorted(stats, key=lambda x: x["correlation_with_correct"], reverse=True)

    except Exception as e:
        logger.warning("Component stats failed: %s", e)
        return []


def _model_health(db: Session) -> list[dict]:
    """MAPE and direction accuracy per model per horizon from model_runs."""
    try:
        rows = db.execute(text("""
            SELECT
                model_type,
                horizon,
                round(avg(wf_mape)::numeric, 2)               AS avg_mape,
                round(avg(wf_direction_accuracy)::numeric, 4)  AS avg_dir_acc,
                count(*)                                        AS n_runs
            FROM model_runs
            WHERE wf_mape IS NOT NULL
            GROUP BY model_type, horizon
            ORDER BY model_type, horizon
        """)).fetchall()

        return [
            {
                "model":          r.model_type,
                "horizon":        r.horizon,
                "avg_mape":       float(r.avg_mape)    if r.avg_mape    else None,
                "avg_dir_acc":    float(r.avg_dir_acc) if r.avg_dir_acc else None,
                "n_runs":         int(r.n_runs),
            }
            for r in rows
        ]
    except Exception as e:
        logger.warning("Model health query failed: %s", e)
        return []
