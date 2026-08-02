from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.services import backtester
from app.services import interval_calibrator

router = APIRouter(prefix="/api/backtest", tags=["backtest"])


@router.get("/summary")
def get_summary(db: Session = Depends(get_db)):
    """Aggregate backtesting statistics: win rates, score-vs-return, coverage."""
    return backtester.get_summary(db)


@router.get("/recent")
def get_recent(limit: int = 100, db: Session = Depends(get_db)):
    """Most recent scored outcomes across all symbols."""
    return backtester.get_recent_outcomes(db, limit=limit)


@router.get("/{symbol}")
def get_symbol(symbol: str, limit: int = 50, db: Session = Depends(get_db)):
    """Scored and pending signal outcomes for one symbol."""
    return backtester.get_symbol_outcomes(db, symbol.upper(), limit=limit)


@router.post("/backfill")
def backfill(db: Session = Depends(get_db)):
    """
    Create SignalOutcome records for any historical BUY/SELL signals that
    predate the backtester wiring. Safe to call multiple times.
    """
    created = backtester.backfill_signal_outcomes(db)
    scored  = backtester.score_pending_outcomes(db)
    return {"backfilled": created, "scored": scored,
            "message": f"Created {created} outcome record(s), scored {scored}."}


@router.post("/score-pending")
def score_pending(db: Session = Depends(get_db)):
    """
    Manually trigger scoring of pending signal outcomes.
    Normally runs automatically on startup and can be called to get fresh scores.
    """
    count = backtester.score_pending_outcomes(db)
    return {"scored": count, "message": f"Scored {count} pending outcome(s)."}


@router.post("/rescore-ohlc")
def rescore_ohlc(db: Session = Depends(get_db)):
    """
    Re-score all existing signal outcomes using the OHLC path method
    (checks max(high)/min(low) between entry and target date for hit_target/hit_stop).
    Safe to call multiple times — only updates rows that already have a target_date.
    """
    count = backtester.rescore_with_ohlc(db)
    return {"rescored": count, "message": f"Re-scored {count} outcome(s) using OHLC path method."}


@router.get("/calibration/scales")
def calibration_scales(db: Session = Depends(get_db)):
    """
    Show current interval calibration scales per model per horizon.
    Scale > 1 means bounds are being widened (actual coverage was below target).
    Scale < 1 means bounds are being narrowed.
    Scale = 1.0 means insufficient history or already well-calibrated.
    """
    from app.services.predictor import MODEL_MODULES, HORIZONS
    results = {}
    for model_name in MODEL_MODULES:
        results[model_name] = {}
        for horizon_name in HORIZONS:
            scale = interval_calibrator.get_scale(db, model_name, horizon_name)
            results[model_name][horizon_name] = scale
    return results
