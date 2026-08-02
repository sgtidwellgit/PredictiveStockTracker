-- =============================================================================
-- StockTracker — PostgreSQL Schema (DDL)
-- =============================================================================
-- This file is a reference snapshot of the database schema, generated from the
-- SQLAlchemy models in app/models/*.py (via sqlalchemy.schema.CreateTable).
--
-- YOU DO NOT NEED TO RUN THIS FILE BY HAND. The application manages its own
-- schema: on every startup, main.py calls `Base.metadata.create_all()` (which
-- creates any missing tables) and then applies a small set of idempotent
-- `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` statements for columns added
-- after the initial release, followed by `CREATE OR REPLACE VIEW v_daily_analysis`.
-- Point a fresh Postgres database at the app (see .env / example.env) and the
-- schema builds itself on first launch.
--
-- This file exists so a reader can understand the data model — table
-- purposes, relationships, and column meanings — without running the app or
-- reading all 15 model files. It reflects the schema as of the current
-- codebase; regenerate it any time with:
--
--     python scripts/dump_schema.py > db/schema.sql
--
-- =============================================================================


-- =============================================================================
-- CORE REFERENCE TABLES
-- =============================================================================

-- One row per tracked ticker. Every other table hangs off stock_id (or the
-- symbol directly). Created lazily the first time a symbol is fetched.
CREATE TABLE stocks (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(10) NOT NULL UNIQUE,
    company_name VARCHAR(255),
    sector VARCHAR(100),
    industry VARCHAR(100),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL
);

-- User's tracked symbol list, independent of `stocks`. Drives the "batch
-- analyze all" background jobs on the dashboard.
CREATE TABLE watchlist (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(10) NOT NULL UNIQUE,
    notes VARCHAR(255),
    active BOOLEAN NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL
);

-- The 8 fixed slots shown on the Market Overview tab's "tracker" widget
-- (index/ETF quotes the user pins for a quick glance, e.g. SPY, QQQ, VIX).
CREATE TABLE market_tracker_slots (
    id SERIAL PRIMARY KEY,
    slot_position INTEGER NOT NULL UNIQUE,
    ticker VARCHAR(20),
    display_name VARCHAR(50),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL
);


-- =============================================================================
-- MARKET DATA (time series, one row per stock per day)
-- =============================================================================

-- Daily OHLCV bars pulled from yfinance / Polygon. `source` + unique
-- (stock_id, price_date, source) lets the same day be stored from more than
-- one provider without collisions.
CREATE TABLE stock_prices (
    id SERIAL PRIMARY KEY,
    stock_id INTEGER NOT NULL REFERENCES stocks (id) ON DELETE CASCADE,
    price_date DATE NOT NULL,
    open NUMERIC(12, 4),
    high NUMERIC(12, 4),
    low NUMERIC(12, 4),
    close NUMERIC(12, 4),
    adj_close NUMERIC(12, 4),
    volume BIGINT,
    source VARCHAR(50) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    UNIQUE (stock_id, price_date, source)
);

-- One row per stock per day of the 20 TA-Lib technical indicators computed
-- from stock_prices (moving averages, MACD, RSI, Bollinger Bands, ATR, etc).
CREATE TABLE technical_indicators (
    id SERIAL PRIMARY KEY,
    stock_id INTEGER NOT NULL REFERENCES stocks (id) ON DELETE CASCADE,
    indicator_date DATE NOT NULL,
    sma_20 NUMERIC(12, 4),
    sma_50 NUMERIC(12, 4),
    sma_200 NUMERIC(12, 4),
    ema_12 NUMERIC(12, 4),
    ema_26 NUMERIC(12, 4),
    macd NUMERIC(12, 6),
    macd_signal NUMERIC(12, 6),
    macd_hist NUMERIC(12, 6),
    rsi_14 NUMERIC(6, 3),
    bb_upper NUMERIC(12, 4),
    bb_mid NUMERIC(12, 4),
    bb_lower NUMERIC(12, 4),
    atr_14 NUMERIC(12, 4),
    volume_sma_20 BIGINT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    UNIQUE (stock_id, indicator_date)
);

-- Latest fundamentals snapshot per stock (one row, overwritten on refetch —
-- see the UNIQUE(stock_id)). Blended from yfinance (PE, EPS, D/E, market cap)
-- and Financial Modeling Prep TTM data (ROIC, FCF, EV/EBITDA) in raw_data.
CREATE TABLE fundamentals (
    id SERIAL PRIMARY KEY,
    stock_id INTEGER NOT NULL UNIQUE REFERENCES stocks (id) ON DELETE CASCADE,
    fetched_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    pe_ratio NUMERIC(10, 2),
    forward_pe NUMERIC(10, 2),
    eps NUMERIC(10, 4),
    eps_growth NUMERIC(8, 4),
    revenue_growth NUMERIC(8, 4),
    profit_margin NUMERIC(8, 4),
    debt_to_equity NUMERIC(10, 4),
    market_cap BIGINT,
    dividend_yield NUMERIC(6, 4),
    next_earnings_date DATE,
    raw_data JSONB
);

-- Individual sentiment observations — one row per article/post/transcript
-- scored by one of the 19 sentiment sources (Reddit, News API, Investing.com
-- RSS feeds, FinBERT/VADER/LLM synthesis, etc). Aggregated with exponential
-- freshness decay (tau=3d) into the sentiment_score shown on signals.
CREATE TABLE sentiment_records (
    id SERIAL PRIMARY KEY,
    stock_id INTEGER NOT NULL REFERENCES stocks (id) ON DELETE CASCADE,
    source VARCHAR(50) NOT NULL,
    sentiment_score NUMERIC(5, 4) NOT NULL,
    magnitude NUMERIC(5, 4),
    headline TEXT,
    raw_text TEXT,
    url TEXT,
    published_at TIMESTAMP WITH TIME ZONE,
    processed_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL
);


-- =============================================================================
-- ML MODELS & PREDICTIONS
-- =============================================================================

-- One row per trained model per stock/horizon/type (linear, lstm, xgboost,
-- transformer, cnn_lstm, lightgbm — 6 model types x 3 horizons = up to 18
-- active rows per stock). Tracks error metrics (MAE/RMSE/R2/MAPE), walk-
-- forward validation results, Optuna-tuned hyperparameters, and feature
-- importances. `is_active` marks which run's predictions are currently used.
CREATE TABLE model_runs (
    id SERIAL PRIMARY KEY,
    stock_id INTEGER NOT NULL REFERENCES stocks (id) ON DELETE CASCADE,
    model_type VARCHAR(50) NOT NULL,
    horizon VARCHAR(20) NOT NULL,
    horizon_days INTEGER NOT NULL,
    trained_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    mae NUMERIC(18, 6),
    rmse NUMERIC(18, 6),
    r2 NUMERIC(12, 6),
    mape NUMERIC(12, 4),
    hyperparameters JSONB,
    model_path TEXT,
    is_active BOOLEAN NOT NULL,
    wf_direction_accuracy NUMERIC(5, 4),
    wf_mape NUMERIC(8, 3),
    wf_n_windows INTEGER,
    market_regime VARCHAR(30),
    feature_importance_json JSONB,
    tune_params JSONB
);

-- One row per individual price forecast made by a model_run for a specific
-- target_date. `actual_price` / `actual_in_bounds` are backfilled once the
-- target date arrives, used to compute realized accuracy and calibrate
-- confidence-interval widths (see interval_calibrator.py).
CREATE TABLE predictions (
    id SERIAL PRIMARY KEY,
    model_run_id INTEGER NOT NULL REFERENCES model_runs (id) ON DELETE CASCADE,
    stock_id INTEGER NOT NULL REFERENCES stocks (id) ON DELETE CASCADE,
    predicted_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    target_date DATE NOT NULL,
    predicted_price NUMERIC(12, 4) NOT NULL,
    lower_bound NUMERIC(12, 4),
    upper_bound NUMERIC(12, 4),
    confidence NUMERIC(5, 4),
    actual_price NUMERIC(12, 4),
    actual_in_bounds BOOLEAN,
    features_snapshot JSONB
);

-- Learned blending weights for the 8 signal-score components (price
-- magnitude, model agreement, sentiment, technical, fundamental, macro,
-- insider, market intel). Recalibrated nightly from signal_outcomes once
-- >=30 scored signals exist; falls back to hand-tuned defaults until then.
-- One row per calibration run (history is kept; latest row wins).
CREATE TABLE component_weights (
    id SERIAL PRIMARY KEY,
    weights JSON NOT NULL,
    n_samples INTEGER NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL
);


-- =============================================================================
-- SIGNALS & OUTCOMES (the trading recommendation engine + its scoreboard)
-- =============================================================================

-- One row per BUY/HOLD/SELL recommendation generated by the signal engine
-- for a stock+horizon. `score` is the 0-139 point total across 8 weighted
-- components (see component_scores JSONB and the README scoring section).
-- `data_quality_flags` / confidence_* columns record the 4 confidence
-- dimensions (model, data, signal, trade-setup) and any Do-Not-Trade states.
CREATE TABLE signals (
    id SERIAL PRIMARY KEY,
    stock_id INTEGER NOT NULL REFERENCES stocks (id) ON DELETE CASCADE,
    generated_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    horizon VARCHAR(20) NOT NULL,
    signal VARCHAR(30) NOT NULL,
    score NUMERIC(5, 1),
    market_regime VARCHAR(30),
    current_price NUMERIC(12, 4),
    entry_low NUMERIC(12, 4),
    entry_high NUMERIC(12, 4),
    target_price NUMERIC(12, 4),
    stop_loss NUMERIC(12, 4),
    risk_reward NUMERIC(6, 2),
    confidence VARCHAR(10) NOT NULL,
    model_confidence NUMERIC(5, 4),
    data_confidence NUMERIC(5, 4),
    signal_confidence NUMERIC(5, 4),
    trade_setup_confidence NUMERIC(5, 4),
    data_quality_score NUMERIC(5, 3),
    data_quality_flags JSONB,
    timing VARCHAR(80) NOT NULL,
    component_scores JSONB,
    earnings_warning BOOLEAN NOT NULL,
    next_earnings_date DATE,
    target_date DATE
);

-- The backtesting scoreboard: one row per signal, filled in once its
-- target_date has passed. `score_pending_outcomes()` walks the OHLC path
-- (max(high)/min(low) between entry and target) to determine hit_target /
-- hit_stop / return_pct — this is what component_weights and the meta-model
-- learn from, and what /api/backtest reports summarize.
CREATE TABLE signal_outcomes (
    id SERIAL PRIMARY KEY,
    signal_id INTEGER NOT NULL REFERENCES signals (id) ON DELETE CASCADE,
    stock_id INTEGER NOT NULL REFERENCES stocks (id) ON DELETE CASCADE,
    symbol VARCHAR(20) NOT NULL,
    generated_at TIMESTAMP WITH TIME ZONE NOT NULL,
    horizon_days INTEGER NOT NULL,
    signal_value VARCHAR(30) NOT NULL,
    score NUMERIC(5, 1),
    entry_price NUMERIC(12, 4) NOT NULL,
    target_price NUMERIC(12, 4),
    stop_loss NUMERIC(12, 4),
    actual_price_at_horizon NUMERIC(12, 4),
    hit_target BOOLEAN,
    hit_stop BOOLEAN,
    return_pct NUMERIC(8, 4),
    actual_in_bounds BOOLEAN,
    target_date DATE,
    scored_at TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL
);

-- Denormalized "one row = one full analysis run" snapshot, written each time
-- a stock is analyzed. Holds every model's prediction (model_predictions
-- JSONB, keyed by horizon -> model -> {predicted_price, bounds, confidence}),
-- the full score breakdown, and sentiment — this is what drives the
-- Dashboard/Single Stock tab UI and the v_daily_analysis view below.
-- UNIQUE(stock_id, run_date) means re-analyzing the same stock same day
-- overwrites (upserts) rather than duplicates.
CREATE TABLE daily_analysis_snapshot (
    id SERIAL PRIMARY KEY,
    stock_id INTEGER NOT NULL REFERENCES stocks (id) ON DELETE CASCADE,
    symbol VARCHAR(20) NOT NULL,
    run_date DATE NOT NULL,
    signal VARCHAR(30),
    score NUMERIC(6, 2),
    confidence VARCHAR(20),
    market_regime VARCHAR(30),
    current_price NUMERIC(12, 4),
    target_price NUMERIC(12, 4),
    pct_change NUMERIC(8, 4),
    stop_loss NUMERIC(12, 4),
    risk_reward NUMERIC(8, 4),
    data_quality_score NUMERIC(5, 3),
    model_confidence NUMERIC(5, 4),
    data_confidence NUMERIC(5, 4),
    signal_confidence NUMERIC(5, 4),
    trade_setup_confidence NUMERIC(5, 4),
    score_price_magnitude NUMERIC(6, 2),
    score_model_agreement NUMERIC(6, 2),
    score_sentiment NUMERIC(6, 2),
    score_technical NUMERIC(6, 2),
    score_fundamental NUMERIC(6, 2),
    score_macro NUMERIC(6, 2),
    score_insider NUMERIC(6, 2),
    score_market_intel NUMERIC(6, 2),
    sentiment_score NUMERIC(8, 4),
    sentiment_label VARCHAR(20),
    sentiment_count INTEGER,
    model_predictions JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    CONSTRAINT uq_snapshot_stock_date UNIQUE (stock_id, run_date)
);


-- =============================================================================
-- PAPER TRADING
-- =============================================================================

-- Simulated position ledger. A paper trade is opened automatically when a
-- signal crosses the auto-trade score threshold, and closed on STOP_HIT,
-- TARGET_HIT, EXPIRED (target_date passed), SIGNAL_REVERSED, or MANUAL close.
-- `is_open` + the exit_* columns give a full realized P&L history.
CREATE TABLE paper_trades (
    id SERIAL PRIMARY KEY,
    signal_id INTEGER REFERENCES signals (id) ON DELETE SET NULL,
    stock_id INTEGER NOT NULL REFERENCES stocks (id) ON DELETE CASCADE,
    symbol VARCHAR(20) NOT NULL,
    direction VARCHAR(4) NOT NULL,
    opened_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    entry_price NUMERIC(12, 4),
    position_size NUMERIC(12, 2),
    shares NUMERIC(12, 4),
    stop_loss NUMERIC(12, 4),
    target_price NUMERIC(12, 4),
    closed_at TIMESTAMP WITH TIME ZONE,
    exit_price NUMERIC(12, 4),
    exit_reason VARCHAR(20),
    pnl_pct NUMERIC(8, 4),
    pnl_dollars NUMERIC(12, 2),
    is_open BOOLEAN NOT NULL
);


-- =============================================================================
-- BACKGROUND JOB TRACKING
-- =============================================================================

-- One row per "analyze whole watchlist" / deep walk-forward / hyperparameter
-- tuning background job kicked off from the UI.
CREATE TABLE analysis_jobs (
    id VARCHAR(36) PRIMARY KEY,
    job_type VARCHAR(30) NOT NULL,
    status VARCHAR(20) NOT NULL,
    total_symbols INTEGER NOT NULL,
    done_count INTEGER NOT NULL,
    error_count INTEGER NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL,
    started_at TIMESTAMP WITH TIME ZONE,
    completed_at TIMESTAMP WITH TIME ZONE
);

-- Per-symbol progress rows for an analysis_jobs batch, so the UI can show a
-- live "12/50 done, 1 error" progress bar while a batch job runs.
CREATE TABLE analysis_job_items (
    id SERIAL PRIMARY KEY,
    job_id VARCHAR(36) NOT NULL REFERENCES analysis_jobs (id) ON DELETE CASCADE,
    symbol VARCHAR(20) NOT NULL,
    status VARCHAR(20) NOT NULL,
    error TEXT,
    started_at TIMESTAMP WITH TIME ZONE,
    completed_at TIMESTAMP WITH TIME ZONE
);


-- =============================================================================
-- VIEWS
-- =============================================================================

-- Flattened, human/PgAdmin-friendly read model over daily_analysis_snapshot:
-- unpacks the model_predictions JSONB into one column per model per horizon
-- (linear/lstm/xgboost/transformer/cnn_lstm/lightgbm x 5d/21d/126d) so you
-- can query predictions with plain SQL instead of JSONB path operators.
-- Recreated on every app startup via CREATE OR REPLACE — always in sync with
-- daily_analysis_snapshot's current columns.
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

    -- 5-Day (short) predictions by model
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

    -- 21-Day (medium) predictions
    (model_predictions->'medium'->'linear'->>'predicted_price')::numeric(12,2)      AS linear_21d_price,
    (model_predictions->'medium'->'lstm'->>'predicted_price')::numeric(12,2)        AS lstm_21d_price,
    (model_predictions->'medium'->'xgboost'->>'predicted_price')::numeric(12,2)     AS xgb_21d_price,
    (model_predictions->'medium'->'transformer'->>'predicted_price')::numeric(12,2) AS transformer_21d_price,
    (model_predictions->'medium'->'cnn_lstm'->>'predicted_price')::numeric(12,2)    AS cnnlstm_21d_price,
    (model_predictions->'medium'->'lightgbm'->>'predicted_price')::numeric(12,2)    AS lgbm_21d_price,

    -- 126-Day (long) predictions
    (model_predictions->'long'->'linear'->>'predicted_price')::numeric(12,2)        AS linear_126d_price,
    (model_predictions->'long'->'lstm'->>'predicted_price')::numeric(12,2)          AS lstm_126d_price,
    (model_predictions->'long'->'xgboost'->>'predicted_price')::numeric(12,2)       AS xgb_126d_price,
    (model_predictions->'long'->'transformer'->>'predicted_price')::numeric(12,2)   AS transformer_126d_price,
    (model_predictions->'long'->'cnn_lstm'->>'predicted_price')::numeric(12,2)      AS cnnlstm_126d_price,
    (model_predictions->'long'->'lightgbm'->>'predicted_price')::numeric(12,2)      AS lgbm_126d_price,

    created_at
FROM daily_analysis_snapshot
ORDER BY symbol, run_date DESC;
