from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel

from app.database import get_db
from app.models.stock import Stock
from app.models.prediction import Prediction
from app.services.predictor import run_full_analysis
from app.services import walk_forward as wf_service
from app.services import hypertuner

router = APIRouter(prefix="/api/predictions", tags=["predictions"])


class AnalysisRequest(BaseModel):
    symbol: str
    models: list[str] | None = None
    horizons: list[str] | None = None
    walk_forward: bool = False


@router.post("/analyze")
def analyze(req: AnalysisRequest, db: Session = Depends(get_db)):
    try:
        result = run_full_analysis(db, req.symbol, req.models, req.horizons)
        if req.walk_forward:
            _run_walk_forward(db, req.symbol, result)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _run_walk_forward(db: Session, symbol: str, result: dict) -> None:
    """Append walk-forward validation stats to the analysis result (mutates result)."""
    try:
        import pandas as pd
        from app.models.stock import Stock
        from app.models.price import StockPrice
        from app.services import walk_forward as wf
        from app.services.predictor import MODEL_MODULES

        stock = db.query(Stock).filter(Stock.symbol == symbol.upper()).first()
        if not stock:
            return
        rows = (db.query(StockPrice)
                .filter(StockPrice.stock_id == stock.id, StockPrice.source == "yfinance")
                .order_by(StockPrice.price_date.asc())
                .all())
        if len(rows) < 200:
            result["walk_forward"] = {"error": "insufficient price history"}
            return

        df = pd.DataFrame([{"date": r.price_date, "close": float(r.close)} for r in rows])
        df = df.set_index("date")

        # Only use fast models for WF (skip LSTM/Transformer to keep it reasonable)
        fast_models = {k: v for k, v in MODEL_MODULES.items()
                       if k in ("linear", "xgboost", "lightgbm")}
        result["walk_forward"] = wf.validate_all_models(df, fast_models, horizon_days=5, symbol=symbol)
    except Exception as e:
        result["walk_forward"] = {"error": str(e)}


@router.post("/deep-walk-forward/{symbol}")
def start_deep_wf(symbol: str, horizon_days: int = 5, db: Session = Depends(get_db)):
    """
    Kick off a background deep walk-forward job (LSTM / Transformer / CNN-LSTM).
    Intended for weekend runs — each model takes 20-40 min on the RTX 4090.
    Returns a job_id to poll with GET /deep-walk-forward/status/{job_id}.
    """
    import pandas as pd
    from app.models.price import StockPrice
    from app.database import SessionLocal

    stock = db.query(Stock).filter(Stock.symbol == symbol.upper()).first()
    if not stock:
        raise HTTPException(status_code=404, detail="Stock not found — fetch data first")

    rows = (
        db.query(StockPrice)
        .filter(StockPrice.stock_id == stock.id, StockPrice.source == "yfinance")
        .order_by(StockPrice.price_date.asc())
        .all()
    )
    if len(rows) < 300:
        raise HTTPException(status_code=400, detail="Insufficient price history (need ≥ 300 rows)")

    df = pd.DataFrame([{
        "date":   r.price_date,
        "open":   float(r.open)   if r.open   is not None else None,
        "high":   float(r.high)   if r.high   is not None else None,
        "low":    float(r.low)    if r.low    is not None else None,
        "close":  float(r.close)  if r.close  is not None else None,
        "volume": float(r.volume) if r.volume is not None else 0.0,
    } for r in rows])
    df = df.set_index("date")

    job_id = wf_service.start_deep_wf_job(
        db_factory   = SessionLocal,
        stock_id     = stock.id,
        df           = df,
        symbol       = symbol.upper(),
        horizon_days = horizon_days,
    )
    return {"job_id": job_id, "symbol": symbol.upper(), "horizon_days": horizon_days,
            "message": "Deep walk-forward job started. Poll /deep-walk-forward/status/{job_id} for progress."}


@router.get("/deep-walk-forward/status/{job_id}")
def deep_wf_status(job_id: str):
    """Poll status of a background deep walk-forward job."""
    return wf_service.get_deep_wf_status(job_id)


class TuneRequest(BaseModel):
    model_type:   str = "xgboost"   # "xgboost" or "lightgbm"
    horizon_days: int = 5
    n_trials:     int = 20


@router.post("/tune/{symbol}")
def start_tune(symbol: str, req: TuneRequest, db: Session = Depends(get_db)):
    """
    Start an Optuna hyperparameter tuning job for XGBoost or LightGBM.
    Uses a walk-forward MAPE objective (true OOS).
    Requires: pip install optuna
    """
    import pandas as pd
    from app.models.price import StockPrice

    stock = db.query(Stock).filter(Stock.symbol == symbol.upper()).first()
    if not stock:
        raise HTTPException(status_code=404, detail="Stock not found")

    rows = (
        db.query(StockPrice)
        .filter(StockPrice.stock_id == stock.id, StockPrice.source == "yfinance")
        .order_by(StockPrice.price_date.asc())
        .all()
    )
    if len(rows) < 120:
        raise HTTPException(status_code=400, detail="Insufficient price history (need ≥ 120 rows)")

    df = pd.DataFrame([{
        "date":   r.price_date,
        "open":   float(r.open)   if r.open   is not None else None,
        "high":   float(r.high)   if r.high   is not None else None,
        "low":    float(r.low)    if r.low    is not None else None,
        "close":  float(r.close)  if r.close  is not None else None,
        "volume": float(r.volume) if r.volume is not None else 0.0,
    } for r in rows])
    df = df.set_index("date")

    try:
        job_id = hypertuner.start_tune_job(
            df           = df,
            symbol       = symbol.upper(),
            model_type   = req.model_type,
            horizon_days = req.horizon_days,
            n_trials     = req.n_trials,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {"job_id": job_id, "symbol": symbol.upper(), "model_type": req.model_type,
            "horizon_days": req.horizon_days, "n_trials": req.n_trials,
            "message": "Tuning job started. Poll /tune/status/{job_id} for progress."}


@router.get("/tune/status/{job_id}")
def tune_status(job_id: str):
    """Poll status of a background Optuna tuning job."""
    return hypertuner.get_tune_status(job_id)


@router.get("/{symbol}/latest")
def latest_predictions(symbol: str, db: Session = Depends(get_db)):
    """Return the most recent stored analysis for a symbol without re-running."""
    from app.models.daily_snapshot import DailySnapshot

    stock = db.query(Stock).filter(Stock.symbol == symbol.upper()).first()
    if not stock:
        raise HTTPException(status_code=404, detail="Stock not found")

    snap = (
        db.query(DailySnapshot)
        .filter(DailySnapshot.stock_id == stock.id)
        .order_by(DailySnapshot.run_date.desc())
        .first()
    )
    if not snap or not snap.model_predictions:
        raise HTTPException(status_code=404, detail="No stored analysis found")

    def _f(v):
        return float(v) if v is not None else None

    signal = {
        "signal":                 snap.signal,
        "score":                  _f(snap.score),
        "confidence":             snap.confidence,
        "market_regime":          snap.market_regime,
        "current_price":          _f(snap.current_price),
        "target_price":           _f(snap.target_price),
        "pct_change":             _f(snap.pct_change),
        "stop_loss":              _f(snap.stop_loss),
        "risk_reward":            _f(snap.risk_reward),
        "model_confidence":       _f(snap.model_confidence),
        "data_confidence":        _f(snap.data_confidence),
        "signal_confidence":      _f(snap.signal_confidence),
        "trade_setup_confidence": _f(snap.trade_setup_confidence),
        "data_quality_score":     _f(snap.data_quality_score),
        "component_scores": {
            "price_magnitude": _f(snap.score_price_magnitude),
            "model_agreement": _f(snap.score_model_agreement),
            "sentiment":       _f(snap.score_sentiment),
            "technical":       _f(snap.score_technical),
            "fundamental":     _f(snap.score_fundamental),
            "macro":           _f(snap.score_macro),
            "insider":         _f(snap.score_insider),
            "market_intel":    _f(snap.score_market_intel),
        },
    }

    return {
        "symbol":       stock.symbol,
        "predictions":  snap.model_predictions,
        "signal":       signal,
        "sentiment":    {
            "score": _f(snap.sentiment_score),
            "label": snap.sentiment_label,
            "count": snap.sentiment_count,
        },
        "data_quality": {"score": _f(snap.data_quality_score)},
        "cached":       True,
        "cached_date":  str(snap.run_date),
    }


@router.get("/{symbol}/history")
def prediction_history(symbol: str, limit: int = 50, db: Session = Depends(get_db)):
    stock = db.query(Stock).filter(Stock.symbol == symbol.upper()).first()
    if not stock:
        raise HTTPException(status_code=404, detail="Stock not found")

    preds = (
        db.query(Prediction)
        .filter(Prediction.stock_id == stock.id)
        .order_by(Prediction.predicted_at.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": p.id,
            "target_date": str(p.target_date),
            "predicted_price": float(p.predicted_price),
            "lower_bound": float(p.lower_bound) if p.lower_bound else None,
            "upper_bound": float(p.upper_bound) if p.upper_bound else None,
            "confidence": float(p.confidence) if p.confidence else None,
            "actual_price": float(p.actual_price) if p.actual_price else None,
            "predicted_at": p.predicted_at.isoformat() if p.predicted_at else None,
        }
        for p in preds
    ]
