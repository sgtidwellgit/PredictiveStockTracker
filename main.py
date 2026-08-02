import asyncio
import uvicorn
import torch
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.config import settings
from app.database import engine, Base
from app.api.stocks import router as stocks_router
from app.api.predictions import router as predictions_router
from app.api.watchlist import router as watchlist_router
from app.api.etrade import router as etrade_router
from app.api.backtest import router as backtest_router
from app.api.market import router as market_router
from app.api.paper_trading import router as paper_router
from app.api.intelligence import router as intelligence_router

# Import all models so SQLAlchemy registers them before create_all
import app.models  # noqa: F401

app = FastAPI(title="StockTracker", version="2.0.0")

app.include_router(stocks_router)
app.include_router(predictions_router)
app.include_router(watchlist_router)
app.include_router(etrade_router)
app.include_router(backtest_router)
app.include_router(market_router)
app.include_router(paper_router)
app.include_router(intelligence_router)
app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/")
def root():
    return FileResponse("app/static/index.html")


_MIGRATION_SQL = """
-- ── signals: widen existing columns, add v2 columns ────────────────────────
ALTER TABLE signals ALTER COLUMN signal TYPE VARCHAR(30);
ALTER TABLE signals ALTER COLUMN timing  TYPE VARCHAR(80);
ALTER TABLE signals ADD COLUMN IF NOT EXISTS market_regime          VARCHAR(30);
ALTER TABLE signals ADD COLUMN IF NOT EXISTS model_confidence       NUMERIC(5,4);
ALTER TABLE signals ADD COLUMN IF NOT EXISTS data_confidence        NUMERIC(5,4);
ALTER TABLE signals ADD COLUMN IF NOT EXISTS signal_confidence      NUMERIC(5,4);
ALTER TABLE signals ADD COLUMN IF NOT EXISTS trade_setup_confidence NUMERIC(5,4);
ALTER TABLE signals ADD COLUMN IF NOT EXISTS data_quality_score     NUMERIC(5,3);
ALTER TABLE signals ADD COLUMN IF NOT EXISTS data_quality_flags     JSONB;

-- ── daily_analysis_snapshot: add v2 columns ─────────────────────────────────
ALTER TABLE daily_analysis_snapshot ADD COLUMN IF NOT EXISTS market_regime          VARCHAR(30);
ALTER TABLE daily_analysis_snapshot ADD COLUMN IF NOT EXISTS data_quality_score     NUMERIC(5,3);
ALTER TABLE daily_analysis_snapshot ADD COLUMN IF NOT EXISTS model_confidence       NUMERIC(5,4);
ALTER TABLE daily_analysis_snapshot ADD COLUMN IF NOT EXISTS data_confidence        NUMERIC(5,4);
ALTER TABLE daily_analysis_snapshot ADD COLUMN IF NOT EXISTS signal_confidence      NUMERIC(5,4);
ALTER TABLE daily_analysis_snapshot ADD COLUMN IF NOT EXISTS trade_setup_confidence NUMERIC(5,4);

-- ── predictions: add calibration column ─────────────────────────────────────
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS actual_in_bounds BOOLEAN;

-- ── model_runs: walk-forward validation results ───────────────────────────────
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS wf_direction_accuracy NUMERIC(5,4);
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS wf_mape               NUMERIC(8,3);
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS wf_n_windows          INTEGER;

-- ── model_runs: regime-aware weighting + feature importance + tuning ──────────
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS market_regime            VARCHAR(30);
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS feature_importance_json  JSONB;
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS tune_params              JSONB;
"""

_SNAPSHOT_VIEW_SQL = """
CREATE OR REPLACE VIEW v_daily_analysis AS
SELECT
    symbol,
    run_date,
    signal,
    market_regime,
    current_price,
    target_price,
    round(pct_change::numeric, 2)          AS expected_move_pct,
    confidence,
    score::text || ' / 139'                AS confidence_n,
    score                                  AS score_raw,
    stop_loss,
    risk_reward,
    (run_date + 5)                         AS target_date_5d,
    data_quality_score,
    round(model_confidence::numeric, 3)       AS model_confidence,
    round(data_confidence::numeric, 3)        AS data_confidence,
    round(signal_confidence::numeric, 3)      AS signal_confidence,
    round(trade_setup_confidence::numeric, 3) AS trade_setup_confidence,
    score_price_magnitude,
    score_model_agreement,
    score_sentiment,
    score_technical,
    score_fundamental,
    score_macro,
    score_insider,
    score_market_intel,
    round(sentiment_score::numeric, 4)     AS sentiment_score,
    sentiment_label,
    sentiment_count,

    -- ── 5-Day (short) predictions by model ──────────────────────────────────
    (model_predictions->'short'->'linear'->>'predicted_price')::numeric(12,2)       AS linear_5d_price,
    (model_predictions->'short'->'linear'->>'lower_bound')::numeric(12,2)           AS linear_5d_low,
    (model_predictions->'short'->'linear'->>'upper_bound')::numeric(12,2)           AS linear_5d_high,
    round((model_predictions->'short'->'linear'->>'confidence')::numeric*100, 1)    AS linear_5d_conf_pct,

    (model_predictions->'short'->'lstm'->>'predicted_price')::numeric(12,2)         AS lstm_5d_price,
    (model_predictions->'short'->'lstm'->>'lower_bound')::numeric(12,2)             AS lstm_5d_low,
    (model_predictions->'short'->'lstm'->>'upper_bound')::numeric(12,2)             AS lstm_5d_high,
    round((model_predictions->'short'->'lstm'->>'confidence')::numeric*100, 1)      AS lstm_5d_conf_pct,

    (model_predictions->'short'->'xgboost'->>'predicted_price')::numeric(12,2)      AS xgb_5d_price,
    (model_predictions->'short'->'xgboost'->>'lower_bound')::numeric(12,2)          AS xgb_5d_low,
    (model_predictions->'short'->'xgboost'->>'upper_bound')::numeric(12,2)          AS xgb_5d_high,
    round((model_predictions->'short'->'xgboost'->>'confidence')::numeric*100, 1)   AS xgb_5d_conf_pct,

    (model_predictions->'short'->'transformer'->>'predicted_price')::numeric(12,2)  AS transformer_5d_price,
    (model_predictions->'short'->'transformer'->>'lower_bound')::numeric(12,2)      AS transformer_5d_low,
    (model_predictions->'short'->'transformer'->>'upper_bound')::numeric(12,2)      AS transformer_5d_high,
    round((model_predictions->'short'->'transformer'->>'confidence')::numeric*100,1) AS transformer_5d_conf_pct,

    (model_predictions->'short'->'cnn_lstm'->>'predicted_price')::numeric(12,2)     AS cnnlstm_5d_price,
    (model_predictions->'short'->'cnn_lstm'->>'lower_bound')::numeric(12,2)         AS cnnlstm_5d_low,
    (model_predictions->'short'->'cnn_lstm'->>'upper_bound')::numeric(12,2)         AS cnnlstm_5d_high,
    round((model_predictions->'short'->'cnn_lstm'->>'confidence')::numeric*100, 1)  AS cnnlstm_5d_conf_pct,

    (model_predictions->'short'->'lightgbm'->>'predicted_price')::numeric(12,2)     AS lgbm_5d_price,
    (model_predictions->'short'->'lightgbm'->>'lower_bound')::numeric(12,2)         AS lgbm_5d_low,
    (model_predictions->'short'->'lightgbm'->>'upper_bound')::numeric(12,2)         AS lgbm_5d_high,
    round((model_predictions->'short'->'lightgbm'->>'confidence')::numeric*100, 1)  AS lgbm_5d_conf_pct,

    -- ── 21-Day (medium) predictions ──────────────────────────────────────────
    (model_predictions->'medium'->'linear'->>'predicted_price')::numeric(12,2)      AS linear_21d_price,
    (model_predictions->'medium'->'lstm'->>'predicted_price')::numeric(12,2)        AS lstm_21d_price,
    (model_predictions->'medium'->'xgboost'->>'predicted_price')::numeric(12,2)     AS xgb_21d_price,
    (model_predictions->'medium'->'transformer'->>'predicted_price')::numeric(12,2) AS transformer_21d_price,
    (model_predictions->'medium'->'cnn_lstm'->>'predicted_price')::numeric(12,2)    AS cnnlstm_21d_price,
    (model_predictions->'medium'->'lightgbm'->>'predicted_price')::numeric(12,2)    AS lgbm_21d_price,

    -- ── 126-Day (long) predictions ────────────────────────────────────────────
    (model_predictions->'long'->'linear'->>'predicted_price')::numeric(12,2)        AS linear_126d_price,
    (model_predictions->'long'->'lstm'->>'predicted_price')::numeric(12,2)          AS lstm_126d_price,
    (model_predictions->'long'->'xgboost'->>'predicted_price')::numeric(12,2)       AS xgb_126d_price,
    (model_predictions->'long'->'transformer'->>'predicted_price')::numeric(12,2)   AS transformer_126d_price,
    (model_predictions->'long'->'cnn_lstm'->>'predicted_price')::numeric(12,2)      AS cnnlstm_126d_price,
    (model_predictions->'long'->'lightgbm'->>'predicted_price')::numeric(12,2)      AS lgbm_126d_price,

    created_at
FROM daily_analysis_snapshot
ORDER BY symbol, run_date DESC;
"""


@app.on_event("startup")
def startup():
    from sqlalchemy import text
    Base.metadata.create_all(bind=engine)
    with engine.connect() as conn:
        for stmt in _MIGRATION_SQL.strip().split(";"):
            stmt = "\n".join(
                ln for ln in stmt.splitlines() if not ln.strip().startswith("--")
            ).strip()
            if stmt:
                conn.execute(text(stmt))
        conn.execute(text("DROP VIEW IF EXISTS v_daily_analysis"))
        conn.execute(text(_SNAPSHOT_VIEW_SQL))
        conn.commit()

    # Backfill + score signal outcomes on every startup
    try:
        from app.database import SessionLocal
        from app.services.backtester import backfill_signal_outcomes, score_pending_outcomes
        from app.services import component_calibrator
        from app.ml.meta_model import train_meta_model
        with SessionLocal() as db:
            backfilled = backfill_signal_outcomes(db)
            scored     = score_pending_outcomes(db)
            if backfilled:
                print(f"  Backtester: backfilled {backfilled} historical signal outcome(s)")
            if scored:
                print(f"  Backtester: scored {scored} pending signal outcome(s)")

            # Calibrate component weights with whatever outcomes exist
            try:
                cal = component_calibrator.recalibrate(db)
                status = "defaults" if cal["n_samples"] < component_calibrator.MIN_OUTCOMES else f"{cal['n_samples']} samples"
                print(f"  Calibrator: component weights loaded ({status})")
            except Exception as ce:
                print(f"  Calibrator: startup calibration failed: {ce}")

            # Retrain meta-model if enough outcomes exist
            try:
                result = train_meta_model(db)
                if result.get("status") == "trained":
                    print(f"  Meta-model: retrained on {result['n_samples']} samples, MAE={result['mae']}")
                elif result.get("status") == "skipped":
                    print(f"  Meta-model: {result['reason']}")
            except Exception as me:
                print(f"  Meta-model: startup retrain failed: {me}")

    except Exception as e:
        print(f"  Backtester startup scoring failed: {e}")

    # Daily auto-scoring loop (runs every 24 hours in the background)
    asyncio.create_task(_daily_scoring_loop())

    device = "CUDA (" + torch.cuda.get_device_name(0) + ")" if torch.cuda.is_available() else "CPU"
    print(f"\n  StockTracker v2 started")
    print(f"  URL:    http://{settings.host}:{settings.port}")
    print(f"  DB:     {settings.db_host}/{settings.db_name}")
    print(f"  Device: {device}\n")


async def _daily_scoring_loop():
    """
    Every 24 hours: score pending outcomes, recalibrate component weights,
    and retrain the meta-model when enough new data has accumulated.
    """
    from app.database import SessionLocal
    from app.services.backtester import score_pending_outcomes
    from app.services import component_calibrator
    from app.ml.meta_model import train_meta_model

    while True:
        await asyncio.sleep(24 * 60 * 60)
        try:
            with SessionLocal() as db:
                scored = score_pending_outcomes(db)
                if scored:
                    print(f"  [Auto-scorer] Scored {scored} pending signal outcome(s)")

                if scored > 0:
                    # Recalibrate component weights with new outcome data
                    try:
                        cal = component_calibrator.recalibrate(db)
                        print(f"  [Calibrator] Weights updated ({cal['n_samples']} samples)")
                    except Exception as ce:
                        print(f"  [Calibrator] Failed: {ce}")

                    # Retrain meta-model when enough outcomes accumulate
                    try:
                        result = train_meta_model(db)
                        if result.get("status") == "trained":
                            print(f"  [Meta-model] Retrained on {result['n_samples']} samples, MAE={result['mae']}")
                        elif result.get("status") == "skipped":
                            print(f"  [Meta-model] Skipped — {result['reason']}")
                    except Exception as me:
                        print(f"  [Meta-model] Retrain failed: {me}")

        except Exception as e:
            print(f"  [Auto-scorer] Failed: {e}")


if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.host, port=settings.port, reload=False)
