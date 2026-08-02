import uuid
import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from pydantic import BaseModel

from app.database import get_db, SessionLocal
from app.models.watchlist import WatchlistItem
from app.models.stock import Stock
from app.models.analysis_job import AnalysisJob, AnalysisJobItem
from app.services.data_fetcher import fetch_prices_yfinance, get_or_create_stock
from app.services.indicators import compute_and_store_indicators
from app.services.sentiment import fetch_all_sentiment, get_aggregate_sentiment
from app.services.predictor import run_full_analysis

router = APIRouter(prefix="/api/watchlist", tags=["watchlist"])


class AddRequest(BaseModel):
    symbol: str
    notes: str | None = None


# ── Watchlist CRUD ────────────────────────────────────────────────────────────

@router.get("/")
def get_watchlist(db: Session = Depends(get_db)):
    items = (
        db.query(WatchlistItem)
        .filter(WatchlistItem.active == True)
        .order_by(WatchlistItem.symbol)
        .all()
    )
    return [{"id": i.id, "symbol": i.symbol, "notes": i.notes} for i in items]


@router.post("/")
def add_to_watchlist(req: AddRequest, db: Session = Depends(get_db)):
    symbol = req.symbol.strip().upper()
    existing = db.query(WatchlistItem).filter(WatchlistItem.symbol == symbol).first()
    if existing:
        if not existing.active:
            existing.active = True
            db.commit()
        return {"symbol": symbol, "status": "active"}
    db.add(WatchlistItem(symbol=symbol, notes=req.notes))
    db.commit()
    return {"symbol": symbol, "status": "added"}


@router.delete("/{symbol}")
def remove_from_watchlist(symbol: str, db: Session = Depends(get_db)):
    item = db.query(WatchlistItem).filter(WatchlistItem.symbol == symbol.upper()).first()
    if not item:
        raise HTTPException(status_code=404, detail="Not in watchlist")
    item.active = False
    db.commit()
    return {"symbol": symbol.upper(), "status": "removed"}


# ── Batch jobs ────────────────────────────────────────────────────────────────

@router.post("/fetch-all")
def fetch_all(background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    """Kick off a DB-persisted background fetch for every watchlist symbol."""
    items   = db.query(WatchlistItem).filter(WatchlistItem.active == True).all()
    symbols = [i.symbol for i in items]
    if not symbols:
        return {"message": "Watchlist is empty"}

    job_id = str(uuid.uuid4())
    job    = AnalysisJob(
        id             = job_id,
        job_type       = "fetch_all",
        status         = "pending",
        total_symbols  = len(symbols),
        started_at     = datetime.now(tz=timezone.utc),
    )
    db.add(job)
    for sym in symbols:
        db.add(AnalysisJobItem(job_id=job_id, symbol=sym, status="pending"))
    db.commit()

    background_tasks.add_task(_run_fetch_batch, job_id, symbols)
    return {"job_id": job_id, "symbols": symbols, "status": "started"}


@router.post("/analyze-all")
def analyze_all(background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    """Run full prediction pipeline on every watchlist symbol."""
    items   = db.query(WatchlistItem).filter(WatchlistItem.active == True).all()
    symbols = [i.symbol for i in items]
    if not symbols:
        return {"message": "Watchlist is empty"}

    job_id = str(uuid.uuid4())
    job    = AnalysisJob(
        id             = job_id,
        job_type       = "analyze_all",
        status         = "pending",
        total_symbols  = len(symbols),
        started_at     = datetime.now(tz=timezone.utc),
    )
    db.add(job)
    for sym in symbols:
        db.add(AnalysisJobItem(job_id=job_id, symbol=sym, status="pending"))
    db.commit()

    background_tasks.add_task(_run_analysis_batch, job_id, symbols)
    return {"job_id": job_id, "symbols": symbols, "status": "started"}


@router.get("/batch-status/{job_id}")
def batch_status(job_id: str, db: Session = Depends(get_db)):
    job = db.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    items  = db.query(AnalysisJobItem).filter(AnalysisJobItem.job_id == job_id).all()
    done   = [i.symbol for i in items if i.status == "complete"]
    errors = [{"symbol": i.symbol, "error": i.error} for i in items if i.status == "error"]
    current_item = next((i.symbol for i in items if i.status == "running"), None)

    return {
        "job_id":  job_id,
        "status":  job.status,
        "total":   job.total_symbols,
        "done":    done,
        "errors":  errors,
        "current": current_item,
    }


# ── Dashboard summary ─────────────────────────────────────────────────────────

@router.get("/summary")
def watchlist_summary(db: Session = Depends(get_db)):
    """Latest signal + sentiment for every watchlist symbol."""
    from app.models.prediction import Prediction
    from app.models.model_run import ModelRun
    from app.models.price import StockPrice
    from app.models.signal import Signal

    items = (
        db.query(WatchlistItem)
        .filter(WatchlistItem.active == True)
        .order_by(WatchlistItem.symbol)
        .all()
    )
    rows = []

    for item in items:
        stock = db.query(Stock).filter(Stock.symbol == item.symbol).first()
        if not stock:
            rows.append({"symbol": item.symbol, "status": "no data"})
            continue

        latest = (
            db.query(Prediction)
            .join(ModelRun)
            .filter(
                Prediction.stock_id == stock.id,
                ModelRun.model_type == "lstm",
                ModelRun.horizon    == "short",
                ModelRun.is_active  == True,
            )
            .order_by(Prediction.predicted_at.desc())
            .first()
        )

        latest_price = (
            db.query(StockPrice)
            .filter(StockPrice.stock_id == stock.id, StockPrice.source == "yfinance")
            .order_by(StockPrice.price_date.desc())
            .first()
        )

        sentiment = get_aggregate_sentiment(db, stock.id, days=7)

        latest_signal = (
            db.query(Signal)
            .filter(Signal.stock_id == stock.id, Signal.horizon == "short")
            .order_by(Signal.generated_at.desc())
            .first()
        )

        row = {
            "symbol":    item.symbol,
            "company":   stock.company_name,
            "last_close": float(latest_price.close) if latest_price else None,
            "sentiment": sentiment,
        }

        if latest:
            predicted   = float(latest.predicted_price)
            last_close  = float(latest_price.close) if latest_price else predicted
            change_pct  = ((predicted - last_close) / last_close * 100) if last_close else 0
            row["prediction"] = {
                "predicted_price": predicted,
                "target_date":     str(latest.target_date),
                "change_pct":      round(change_pct, 2),
                "confidence":      float(latest.confidence) if latest.confidence else None,
            }

        if latest_signal:
            row["signal"] = {
                "signal":           latest_signal.signal,
                "score":            float(latest_signal.score) if latest_signal.score else None,
                "confidence":       latest_signal.confidence,
                "market_regime":    latest_signal.market_regime,
                "timing":           latest_signal.timing,
                "target_price":     float(latest_signal.target_price) if latest_signal.target_price else None,
                "stop_loss":        float(latest_signal.stop_loss) if latest_signal.stop_loss else None,
                "risk_reward":      float(latest_signal.risk_reward) if latest_signal.risk_reward else None,
                "earnings_warning": latest_signal.earnings_warning,
                "data_quality_score": float(latest_signal.data_quality_score) if latest_signal.data_quality_score else None,
            }

        rows.append(row)

    return rows


# ── Background task workers ───────────────────────────────────────────────────

def _run_fetch_batch(job_id: str, symbols: list[str]) -> None:
    for i, sym in enumerate(symbols):
        _set_item_status(job_id, sym, "running")
        try:
            with SessionLocal() as bg_db:
                fetch_prices_yfinance(bg_db, sym)
                stock = bg_db.query(Stock).filter(Stock.symbol == sym).first()
                compute_and_store_indicators(bg_db, stock.id)
                fetch_all_sentiment(bg_db, stock)
            _set_item_status(job_id, sym, "complete")
            _increment_done(job_id)
        except Exception as e:
            _set_item_status(job_id, sym, "error", error=str(e))
            _increment_error(job_id)
        if i < len(symbols) - 1:
            time.sleep(15)

    _finish_job(job_id)


def _run_analysis_batch(job_id: str, symbols: list[str]) -> None:
    for i, sym in enumerate(symbols):
        _set_item_status(job_id, sym, "running")
        try:
            with SessionLocal() as bg_db:
                run_full_analysis(bg_db, sym)
            _set_item_status(job_id, sym, "complete")
            _increment_done(job_id)
        except Exception as e:
            _set_item_status(job_id, sym, "error", error=str(e))
            _increment_error(job_id)
        if i < len(symbols) - 1:
            time.sleep(15)

    _finish_job(job_id)
    _post_analysis_hook()


# ── DB helpers for background workers (each gets its own session) ─────────────

def _set_item_status(job_id: str, symbol: str, status: str, error: str | None = None) -> None:
    try:
        with SessionLocal() as db:
            item = (
                db.query(AnalysisJobItem)
                .filter(AnalysisJobItem.job_id == job_id, AnalysisJobItem.symbol == symbol)
                .first()
            )
            if item:
                item.status = status
                now = datetime.now(tz=timezone.utc)
                if status == "running":
                    item.started_at = now
                elif status in ("complete", "error"):
                    item.completed_at = now
                if error:
                    item.error = error[:500]
                db.commit()
    except Exception:
        pass


def _increment_done(job_id: str) -> None:
    try:
        with SessionLocal() as db:
            job = db.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
            if job:
                job.done_count += 1
                job.status = "running"
                db.commit()
    except Exception:
        pass


def _increment_error(job_id: str) -> None:
    try:
        with SessionLocal() as db:
            job = db.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
            if job:
                job.error_count += 1
                db.commit()
    except Exception:
        pass


def _post_analysis_hook() -> None:
    """Score new outcomes, recalibrate weights, and retrain meta-model after every analyze-all."""
    import logging
    logger = logging.getLogger(__name__)
    try:
        from app.services.backtester import score_pending_outcomes
        from app.services import component_calibrator
        from app.ml.meta_model import train_meta_model

        with SessionLocal() as db:
            scored = score_pending_outcomes(db)
            if scored:
                logger.info("[Post-batch] Scored %d new outcome(s)", scored)

        with SessionLocal() as db:
            cal = component_calibrator.recalibrate(db)
            logger.info("[Post-batch] Weights recalibrated (%d samples)", cal["n_samples"])

        with SessionLocal() as db:
            result = train_meta_model(db)
            if result.get("status") == "trained":
                logger.info("[Post-batch] Meta-model retrained on %d samples, MAE=%.4f",
                            result["n_samples"], result["mae"] or 0)
    except Exception as e:
        logging.getLogger(__name__).warning("[Post-batch] Hook failed: %s", e)


def _finish_job(job_id: str) -> None:
    try:
        with SessionLocal() as db:
            job = db.query(AnalysisJob).filter(AnalysisJob.id == job_id).first()
            if job:
                job.status       = "complete"
                job.completed_at = datetime.now(tz=timezone.utc)
                db.commit()
    except Exception:
        pass
