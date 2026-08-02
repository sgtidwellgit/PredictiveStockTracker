# StockTracker — Architecture Document

> Generated 2026-05-28. Updated 2026-06-01 (v6: OHLC-path backtester, direction classifier + Platt calibration, regime-aware model weights, deep model walk-forward (weekend background job), feature importance tracking, Optuna hyperparameter tuning, horizon-specific feature sets, meta-model stacking, full predictor wiring for all new services).

---

## Table of Contents

1. [Solution Structure](#1-solution-structure)
2. [Dependency Map](#2-dependency-map)
3. [Layered Architecture](#3-layered-architecture)
4. [Key Method Interactions](#4-key-method-interactions)
5. [Class & Interface Relationships](#5-class--interface-relationships)
6. [Cross-Cutting Concerns](#6-cross-cutting-concerns)
7. [Canonical File Map](#7-canonical-file-map)
8. [Top Hot Paths](#8-top-hot-paths)
9. [Appendix — Scoring Breakdown](#appendix--scoring-breakdown)

---

## 1. Solution Structure

| Path | Type | Purpose |
|---|---|---|
| `main.py` | FastAPI entry point | ASGI app, router mounts, startup migrations, idempotent schema evolution |
| `app/config.py` | Configuration | Pydantic BaseSettings (.env → typed config); adds `fmp_api_key`, `llm_model_path` |
| `app/database.py` | Infrastructure | SQLAlchemy engine, session factory, Base |
| `app/api/stocks.py` | API Router | Stock fetch, prices, sentiment endpoints |
| `app/api/predictions.py` | API Router | Full ML analysis, deep walk-forward job control, Optuna tuning job control, prediction history |
| `app/api/watchlist.py` | API Router | Watchlist CRUD + batch background jobs |
| `app/api/etrade.py` | API Router | E*TRADE OAuth + quote/portfolio |
| `app/api/backtest.py` | API Router | Signal outcome scoring: summary stats, score-bucket analysis, per-symbol history, backfill, manual score trigger, OHLC rescore, calibration scales |
| `app/api/market.py` | API Router | Market Overview: tracker slots, intraday quotes, movers, sectors |
| `app/api/paper_trading.py` | API Router | Paper trade ledger: positions, history, stats, manual close, stop/target check |
| `app/models/*.py` | ORM Layer | 14 SQLAlchemy table models |
| `app/services/predictor.py` | Orchestrator | Master pipeline: data → features → regime detection → ML × 32 → direction classifier → walk-forward → regime-aware weights → signal → meta-model → snapshot |
| `app/services/signal_engine.py` | Domain Logic | 8-component 0-139 scoring, BUY/HOLD/SELL, 6 Do-Not-Trade states, two-tier volatility (hard block >8% ATR, soft warning 5-8%), 4 confidence dimensions, explainability, auto paper trade |
| `app/services/walk_forward.py` | Domain Logic | Fast-model sliding-window OOS validation (linear/xgb/lgbm); deep-model background jobs (LSTM/Transformer/CNN-LSTM) triggered on demand |
| `app/services/hypertuner.py` | Domain Logic | Optuna hyperparameter tuning with WF-MAPE objective for XGBoost and LightGBM; background thread; saves best params as JSON |
| `app/services/paper_trading.py` | Domain Logic | Paper trade ledger: open/close/P&L; STOP_HIT, TARGET_HIT, EXPIRED, SIGNAL_REVERSED, MANUAL |
| `app/services/market_features.py` | Feature Enrichment | VIX, sector ETF, FRED, EDGAR, market intel, FMP beat-rate override |
| `app/services/sentiment.py` | Sentiment | 19 sources, exponential freshness decay (τ=3d), weighted aggregation, LLM synthesis last |
| `app/services/sentiment_calibrator.py` | Sentiment | Learns source weights from backtesting outcomes; defaults until ≥30 scored signals |
| `app/services/llm_sentiment.py` | LLM | Qwen2.5-7B-Instruct local (RTX 4090); singleton load/unload around bulk scoring |
| `app/services/investing_com.py` | RSS | 5 Investing.com feeds: analyst ratings, earnings, transcripts, insider trading, company news |
| `app/services/fmp.py` | External API | Financial Modeling Prep: analyst grades, earnings surprises, social sentiment, key metrics TTM, transcripts, news (240 calls/day budget) |
| `app/services/market_overview.py` | External API | Intraday quotes (yfinance), top movers (Polygon), sector performance (ETFs) |
| `app/services/fred.py` | External API | FRED macro time-series |
| `app/services/edgar.py` | External API | SEC Form 4 insider + 8-K events |
| `app/services/market_intel.py` | External API | Analyst consensus, earnings, short interest, options |
| `app/services/data_fetcher.py` | External API | yfinance / Polygon OHLCV |
| `app/services/indicators.py` | Computation | TA-lib 20 technical indicators |
| `app/services/fundamentals.py` | External API | PE, EPS, D/E, market cap (yfinance) + ROIC/FCF/EV-EBITDA (FMP TTM) |
| `app/services/backtester.py` | Domain Logic | OHLC-path outcome scoring: `score_pending_outcomes()` uses max(high)/min(low) between entry and target date; `rescore_with_ohlc()` retroactively fixes existing rows; `backfill_signal_outcomes()`; score-bucket analysis |
| `app/services/finbert_sentiment.py` | ML | FinBERT NLP model (CUDA), VADER fallback |
| `app/services/etrade.py` | External API | E*TRADE OAuth 1.0a, quotes, portfolio |
| `app/services/regime_detector.py` | Domain Logic | Market regime classification (bull/bear/volatile/sideways/rate_shock/earnings_week); 4h in-process cache |
| `app/services/model_weighter.py` | Domain Logic | Ensemble weighting: (1/MAE) × wf_dir_acc² × 1.5× regime boost for regime-matched runs |
| `app/services/interval_calibrator.py` | Domain Logic | Empirical CI calibration: tracks `actual_in_bounds` rate, computes `scale = TARGET_COVERAGE / actual_coverage` (clamp 0.5–3.0, min 50 samples, 6h cache); exposed via `GET /api/backtest/calibration/scales` |
| `app/services/data_quality.py` | Domain Logic | DataQualityReport: gap detection, staleness, min-row checks |
| `app/ml/features.py` | ML | `build_sequence_features()`, `build_tabular_features(horizon_days)` — horizon-specific feature exclusion (macro/insider excluded at 1d/5d; all included at 126d) |
| `app/ml/linear.py` | ML Model | Ridge + PolynomialFeatures; shared tabular features |
| `app/ml/lstm.py` | ML Model | PyTorch LSTM (128 hidden, 2 layers) |
| `app/ml/transformer.py` | ML Model | Multi-head attention Transformer |
| `app/ml/cnn_lstm.py` | ML Model | CNN feature extractor + LSTM |
| `app/ml/xgboost_model.py` | ML Model | XGBoost (CUDA); loads Optuna best params from JSON if available; returns `feature_importance_json` (full) + `top_features` (top 10) |
| `app/ml/lightgbm_model.py` | ML Model | LightGBM (GPU→CPU fallback); same Optuna + feature importance pattern as XGBoost |
| `app/ml/direction_classifier.py` | ML Model | XGBoost multiclass (UP/DOWN/FLAT) with Platt scaling (CalibratedClassifierCV); horizon-specific flat bands; returns calibrated probabilities + entropy-based confidence |
| `app/ml/meta_model.py` | ML Model | LightGBM meta-learner trained on component scores + market context → predicted return_pct; falls back to None until ≥30 scored outcomes |
| `app/ml/naive_last_close.py` | ML Baseline | Last-close carry-forward baseline |
| `app/ml/naive_ma_20.py` | ML Baseline | 20-day moving average baseline |
| `app/static/index.html` | Frontend | Single-page app shell (6 tabs: Dashboard \| Single Stock \| E*TRADE \| Market Overview \| Paper Trading \| Backtesting); Deep WF + Tune buttons in Single Stock tab |
| `app/static/css/style.css` | Frontend | Dark theme, responsive grid, market tracker card styles, paper trading stats bar |
| `app/static/js/app.js` | Frontend | Vanilla JS routing, Chart.js, batch polling, direction classifier cards, meta-model display, deep WF and tuning job polling |

---

## 2. Dependency Map

### External Python Dependencies

```mermaid
graph TD
    subgraph Web["Web Layer"]
        fastapi["fastapi 0.115"]
        uvicorn["uvicorn[standard] 0.30"]
    end

    subgraph DB["Database"]
        sqlalchemy["sqlalchemy 2.0"]
        psycopg2["psycopg2 2.9"]
    end

    subgraph DataFetch["Market Data"]
        yfinance["yfinance 0.2.44"]
        requests["requests 2.32"]
        praw["praw 7.7 (Reddit)"]
        newsapi["newsapi-python 0.2.7"]
        rauth["rauth 0.7.3 (E*TRADE OAuth)"]
    end

    subgraph Sentiment["Sentiment / NLP"]
        transformers["transformers 4.45 (FinBERT + Qwen LLM)"]
        vader["vaderSentiment 3.3.2"]
        torch["torch (CUDA — RTX 4090)"]
    end

    subgraph ML["Machine Learning"]
        sklearn["scikit-learn 1.5.2 (Ridge, CalibratedClassifierCV)"]
        xgboost["xgboost 2.1.1 (CUDA — regression + classifier)"]
        lightgbm["lightgbm 4.3.0 (GPU→CPU — regression + meta-model)"]
        torch2["torch (LSTM / Transformer / CNN-LSTM)"]
        ta["ta 0.11.0 (TA indicators)"]
        optuna["optuna (manual install) — hyperparameter search"]
    end

    subgraph DataProcessing["Data Processing"]
        pandas["pandas 2.2.3"]
        numpy["numpy 1.26.4"]
    end

    subgraph Config["Config"]
        pydantic["pydantic 2.9.2"]
        pydanticSettings["pydantic-settings 2.5.2"]
    end

    fastapi --> sqlalchemy
    fastapi --> pydantic
    sqlalchemy --> psycopg2
    sqlalchemy --> pandas
    yfinance --> pandas
    ta --> pandas
    sklearn --> numpy
    xgboost --> numpy
    lightgbm --> numpy
    torch --> numpy
    transformers --> torch
    optuna --> xgboost
    optuna --> lightgbm
```

### Internal Module Dependencies

```mermaid
graph TD
    subgraph API["app/api (Routers)"]
        R_stocks["stocks.py"]
        R_pred["predictions.py\n(+deep WF endpoints\n+tuning endpoints)"]
        R_watch["watchlist.py"]
        R_etrade["etrade.py"]
        R_back["backtest.py\n(+rescore-ohlc)"]
        R_mkt["market.py"]
        R_paper["paper_trading.py"]
    end

    subgraph Services["app/services (Business Logic)"]
        S_pred["predictor.py\n(orchestrator)"]
        S_sig["signal_engine.py"]
        S_wf["walk_forward.py\n(fast + deep WF jobs)"]
        S_ht["hypertuner.py\n(Optuna background)"]
        S_pt["paper_trading.py"]
        S_feat["market_features.py"]
        S_sent["sentiment.py\n19 sources + freshness decay"]
        S_cal["sentiment_calibrator.py"]
        S_llm["llm_sentiment.py\nQwen2.5-7B"]
        S_ic["investing_com.py\n5 RSS feeds"]
        S_fmp["fmp.py\nFMP API"]
        S_mkov["market_overview.py"]
        S_data["data_fetcher.py"]
        S_ind["indicators.py"]
        S_fund["fundamentals.py"]
        S_fred["fred.py"]
        S_edgar["edgar.py"]
        S_intel["market_intel.py"]
        S_etrade["etrade.py"]
        S_finbert["finbert_sentiment.py"]
        S_bt["backtester.py\n(OHLC path scoring)"]
        S_dq["data_quality.py"]
        S_reg["regime_detector.py"]
        S_mw["model_weighter.py\n(1/MAE × wf_dir_acc² × regime_boost)"]
        S_ic2["interval_calibrator.py"]
    end

    subgraph ML["app/ml (Models)"]
        ML_feat["features.py\n(horizon-specific exclusions)"]
        ML_lin["linear.py"]
        ML_lstm["lstm.py"]
        ML_tx["transformer.py"]
        ML_cnn["cnn_lstm.py"]
        ML_xgb["xgboost_model.py\n(+feature_importance_json\n+tune_params)"]
        ML_lgb["lightgbm_model.py\n(+feature_importance_json\n+tune_params)"]
        ML_dir["direction_classifier.py\n(XGB multiclass + Platt)"]
        ML_meta["meta_model.py\n(LightGBM stacking)"]
        ML_nlc["naive_last_close.py"]
        ML_nma["naive_ma_20.py"]
    end

    subgraph ORM["app/models (ORM)"]
        M_stock["stock.py"]
        M_price["price.py"]
        M_ind["indicator.py"]
        M_sent["sentiment.py"]
        M_fund["fundamental.py"]
        M_mrun["model_run.py\n(+wf_* +market_regime\n+feature_importance_json\n+tune_params)"]
        M_pred["prediction.py"]
        M_sig["signal.py"]
        M_so["signal_outcome.py"]
        M_watch["watchlist.py"]
        M_snap["daily_snapshot.py"]
        M_job["analysis_job.py"]
        M_mkt["market_tracker.py"]
        M_pt["paper_trade.py"]
    end

    R_pred --> S_pred
    R_pred --> S_wf
    R_pred --> S_ht
    R_stocks --> S_data
    R_stocks --> S_ind
    R_stocks --> S_sent
    R_watch --> S_pred
    R_watch --> S_data
    R_etrade --> S_etrade
    R_back --> S_bt
    R_mkt --> S_mkov
    R_paper --> S_pt

    S_pred --> S_data
    S_pred --> S_feat
    S_pred --> S_fund
    S_pred --> S_sent
    S_pred --> S_sig
    S_pred --> S_dq
    S_pred --> S_reg
    S_pred --> S_mw
    S_pred --> S_ic2
    S_pred --> S_wf
    S_pred --> ML_lin
    S_pred --> ML_lstm
    S_pred --> ML_tx
    S_pred --> ML_cnn
    S_pred --> ML_xgb
    S_pred --> ML_lgb
    S_pred --> ML_dir
    S_pred --> ML_meta
    S_pred --> ML_nlc
    S_pred --> ML_nma

    S_sig --> S_pt
    S_sig --> S_bt

    S_feat --> S_fred
    S_feat --> S_edgar
    S_feat --> S_intel
    S_feat --> S_fmp

    S_sent --> S_finbert
    S_sent --> S_ic
    S_sent --> S_fmp
    S_sent --> S_llm
    S_sent --> S_cal

    S_fund --> S_fmp
    S_mkov --> S_fmp
    S_wf --> ML_lin
    S_wf --> ML_xgb
    S_wf --> ML_lgb
    S_wf --> ML_lstm
    S_wf --> ML_tx
    S_wf --> ML_cnn

    S_ht --> ML_xgb
    S_ht --> ML_lgb
    S_ht --> ML_feat

    ML_lin --> ML_feat
    ML_lstm --> ML_feat
    ML_tx --> ML_feat
    ML_cnn --> ML_feat
    ML_xgb --> ML_feat
    ML_lgb --> ML_feat
    ML_dir --> ML_feat
```

---

## 3. Layered Architecture

```mermaid
graph TB
    subgraph Presentation["Presentation Layer (Browser)"]
        UI["index.html + app.js\nVanilla JS SPA\n6 Tabs: Dashboard | Single Stock | E*TRADE | Market Overview | Paper Trading | Backtesting\nNew: Deep WF button, Tune button, direction classifier cards, meta-model panel"]
        ChartJS["Chart.js 4.4.3\n(Price, Prediction, Mini Intraday Charts)"]
    end

    subgraph API_Layer["API Layer (FastAPI)"]
        stocks_api["GET /api/stocks/*\nPOST /{symbol}/fetch"]
        pred_api["POST /api/predictions/analyze\nPOST /deep-walk-forward/{symbol}\nGET /deep-walk-forward/status/{job_id}\nPOST /tune/{symbol}\nGET /tune/status/{job_id}\nGET /history"]
        watch_api["GET|POST|DELETE /api/watchlist/*\nPOST /fetch-all | /analyze-all\nGET /batch-status/{id}"]
        etrade_api["GET /api/etrade/status|authorize\nPOST /verify\nGET /quote|/portfolio"]
        back_api["GET /api/backtest/summary|recent|{symbol}\nPOST /backfill|/score-pending|/rescore-ohlc\nGET /calibration/scales"]
        mkt_api["GET /api/market/slots|quote/{t}|movers|sectors\nPUT /api/market/slots"]
        paper_api["GET /api/paper/positions|history|stats\nPOST /paper/close/{id}|/check"]
    end

    subgraph Orchestration["Orchestration Layer"]
        predictor["predictor.py\nrun_full_analysis()\n1. Regime detection (early)\n2. 32 model train+predict\n3. Direction classifier per horizon\n4. Walk-forward update (fast models)\n5. Regime-aware model weights\n6. Signal generation\n7. Meta-model prediction\n8. Snapshot upsert"]
    end

    subgraph Domain["Domain / Signal Layer"]
        signal_engine["signal_engine.py\n0-139 Scoring\nBUY | HOLD | SELL\n6 Do-Not-Trade states\nTwo-tier volatility: >8%=hard block, 5-8%=soft warning\n4 confidence dimensions (0.0-1.0)\nExplainability (_build_explanation)\nAuto paper trade hook"]
        walk_forward["walk_forward.py\nFast: 252d train / 21d step (auto, post-analysis)\nDeep: 252d train / 42d step (manual trigger, background thread)\nvalidate() → dir_accuracy, MAPE\nstart_deep_wf_job() → job_id (poll via API)"]
        hypertuner["hypertuner.py\nOptuna study per model×symbol×horizon\nObjective: WF-MAPE (4 sliding windows)\nSaves best params JSON to models_saved/\nXGBoost + LightGBM search spaces\nBackground thread; poll via API"]
        paper_trading["paper_trading.py\nopen_trade() — BUY/SELL signals\ncheck_and_close_trades()\nSIGNAL_REVERSED on flip\nP&L tracking"]
        backtester["backtester.py\nOHLC-path scoring: max(high)/min(low) between entry and target date\nhit_target/hit_stop based on candle extremes, not closing price\nrescore_with_ohlc() — retroactive fix for all existing rows"]
        calibrator["sentiment_calibrator.py\nLearns source weights from backtesting outcomes"]
    end

    subgraph Features["Feature Engineering Layer"]
        market_feat["market_features.enrich()\nVIX · Sector · FRED · EDGAR · Intel · FMP beat-rate"]
        feat_builder["ml/features.py\nbuild_sequence_features()\nbuild_tabular_features(horizon_days)\n≤1d: price+tech only\n≤5d: exclude macro+insider\n≤21d: exclude macro\n126d: all features"]
        dq["data_quality.py\nDataQualityReport"]
        regime["regime_detector.py\nbull|bear|volatile|sideways|rate_shock|earnings_week\n4h in-process cache"]
        mw["model_weighter.py\n(1/MAE) × wf_dir_acc² × regime_boost(1.5×)\nWF-informed + regime-aware ensemble weights"]
    end

    subgraph MLModels["ML Model Layer"]
        regression["8 Regression Models × 4 Horizons\nLinear · LSTM · Transformer · CNN-LSTM\nXGBoost · LightGBM · Last-Close · MA-20"]
        direction["direction_classifier.py\nXGBoost multiclass UP/DOWN/FLAT\nPlatt scaling (CalibratedClassifierCV)\nPer-horizon flat bands\nEntropy-based direction confidence"]
        meta["meta_model.py\nLightGBM meta-learner\nInputs: 8 component scores + regime + sentiment + DQ\nOutput: predicted return_pct\nActive after ≥30 scored outcomes"]
    end

    subgraph DataServices["Data Services Layer"]
        data_fetch["data_fetcher.py\nyfinance / Polygon OHLCV"]
        indicators["indicators.py\nTA: SMA/EMA/MACD/RSI/BB/ATR"]
        sentiment["sentiment.py\n19 Sources\nfreshness decay τ=3d"]
        fundamentals["fundamentals.py\nyfinance + FMP TTM metrics"]
        mkoverview["market_overview.py\nIntraday · Movers · Sectors"]
    end

    subgraph SentimentSources["Sentiment Sources (19 total)"]
        finbert["finbert_sentiment.py\nFinBERT NLP + VADER"]
        llm["llm_sentiment.py\nQwen2.5-7B-Instruct (RTX 4090)\nLoads on demand, unloads after batch"]
        ic["investing_com.py\n5 RSS feeds: analyst/earnings/\ntranscripts/insider/company"]
        fmp_s["fmp.py (sentiment)\nAnalyst grades · Social sentiment · News"]
        mw_rss["MarketWatch RSS\n4 feeds: pulse/top/realtime/bulletins"]
        others["alphavantage · stocktwits · reddit×4\nyfinance news · newsapi\ngoogle trends · fear_greed\nput_call_ratio · edgar_8k"]
    end

    subgraph ExternalAPIs["External API Layer"]
        yf["yfinance"]
        fred_api["FRED API\nMacro Series"]
        edgar_api["SEC EDGAR\nForm 4 + 8-K"]
        intel_api["yfinance\nAnalyst/Earnings/Short/Options"]
        reddit_api["Reddit Public JSON\n4 subreddits"]
        av_api["Alpha Vantage\nNews Sentiment"]
        cnn_fg["CNN Fear & Greed"]
        etrade_ext["E*TRADE API\nOAuth 1.0a Production"]
        fmp_ext["FMP API\n240 calls/day · 150+ endpoints"]
        polygon_ext["Polygon API\nMovers snapshot"]
    end

    subgraph Persistence["Persistence Layer (PostgreSQL)"]
        pg[("PostgreSQL\nstocks · stock_prices · technical_indicators\nsentiment_records · fundamentals\nmodel_runs (+wf_direction_accuracy, wf_mape, wf_n_windows,\n  market_regime, feature_importance_json, tune_params)\npredictions · signals · signal_outcomes\nwatchlist · daily_analysis_snapshot\nanalysis_jobs · market_tracker_slots\npaper_trades\nVIEW: v_daily_analysis\nmodels_saved/*.json (Optuna best params, per symbol×model×horizon)")]
    end

    UI --> stocks_api & pred_api & watch_api & etrade_api & back_api & mkt_api & paper_api

    pred_api --> predictor

    watch_api --> predictor

    predictor --> market_feat & fundamentals & sentiment & signal_engine
    predictor --> feat_builder & dq & regime & mw
    predictor --> walk_forward
    predictor --> regression & direction & meta

    signal_engine --> backtester
    signal_engine --> paper_trading
    walk_forward --> regression
    sentiment --> calibrator

    market_feat --> fred_api & edgar_api & intel_api & fmp_ext
    data_fetch --> yf & polygon_ext

    sentiment --> finbert & llm & ic & fmp_s & mw_rss & others
    fundamentals --> yf & fmp_ext
    mkoverview --> yf & polygon_ext

    predictor --> pg
    signal_engine --> pg
    walk_forward --> pg
    paper_trading --> pg
    data_fetch --> pg & yf
    indicators --> pg
    sentiment --> pg
    fundamentals --> pg
    mkoverview --> pg
```

---

## 4. Key Method Interactions

### 4.1 — Full Stock Analysis (Primary Hot Path)

```mermaid
sequenceDiagram
    participant Browser
    participant API as predictions.py
    participant Pred as predictor.py
    participant Reg as regime_detector.py
    participant MF as market_features.py
    participant Sent as sentiment.py
    participant ML as ml/*.py (×8)
    participant Dir as direction_classifier.py
    participant WF as walk_forward.py
    participant MW as model_weighter.py
    participant SE as signal_engine.py
    participant Meta as meta_model.py
    participant PT as paper_trading.py
    participant DB as PostgreSQL

    Browser->>API: POST /api/predictions/analyze {symbol, models, horizons}
    API->>Pred: run_full_analysis(db, symbol)
    Pred->>DB: SELECT stock WHERE symbol=X
    Pred->>DB: SELECT stock_prices (750d)
    Pred->>MF: enrich(df, sector, ticker)
    MF-->>Pred: df + VIX, FRED, EDGAR, Intel, FMP beat-rate columns
    Pred->>DB: UPSERT fundamentals (yfinance + FMP TTM)
    Pred->>Sent: get_aggregate_sentiment(db, stock_id, 7d)
    Sent-->>Pred: {score, label, by_source} — calibrated + decayed weights

    Note over Pred,Reg: Regime detected once, reused for weights and ModelRun storage
    Pred->>Reg: detect_regime()
    Reg-->>Pred: "bull_trend" | "bear_trend" | ... (4h cached)

    loop For each horizon (1d / 5d / 21d / 126d)
        Pred->>MW: get_weights(db, stock_id, horizon, current_regime)
        MW-->>Pred: {model: weight} — regime-boosted if ModelRun.market_regime matches
        Pred->>Dir: direction_classifier.train(df, horizon_days, symbol)
        Pred->>Dir: direction_classifier.predict(df, horizon_days, symbol)
        Dir-->>Pred: {up_prob, down_prob, flat_prob, direction, direction_confidence, is_calibrated}
        loop For each model (linear, lstm, xgboost, transformer, cnn_lstm, lightgbm, naive×2)
            Pred->>ML: model.train(df, horizon_days, symbol)
            Note over ML: horizon_days passed to build_tabular_features → horizon-specific columns excluded
            ML-->>Pred: {mae, rmse, r2, mape, model_path, feature_importance_json, tune_params}
            Pred->>ML: model.predict(df, horizon_days, symbol)
            ML-->>Pred: {predicted_price, lower_bound, upper_bound, confidence}
            Pred->>DB: INSERT ModelRun (now includes market_regime, feature_importance_json, tune_params)
            Pred->>DB: INSERT Prediction
        end
    end

    Note over Pred,WF: Walk-forward runs for fast models (linear/xgb/lgbm) on short horizon
    Pred->>WF: _run_walk_forward_update(db, stock_id, df)
    WF->>WF: slide 252d window in 21d steps → train/predict on held-out data
    WF->>DB: UPDATE ModelRun SET wf_direction_accuracy, wf_mape, wf_n_windows
    Note over WF: Skips if ModelRun already has WF result < 7 days old

    Pred->>SE: generate_and_store(db, stock, predictions, sentiment)
    SE->>SE: check do-not-trade gates (6 states)
    SE->>SE: score 8 components → 0-139 total
    SE->>SE: _build_explanation() → plain-English reason string
    SE->>DB: INSERT Signal (score 0-139, BUY|HOLD|SELL or DNT state, explanation)
    SE->>PT: open_trade() if BUY|SELL and no open trade in same direction
    PT->>DB: INSERT PaperTrade

    Note over Pred,Meta: Meta-model runs after signal is available (needs component_scores)
    Pred->>Meta: predict_meta(component_scores, current_regime, sentiment_score, dq_score, signal)
    Meta-->>Pred: {predicted_return_pct, meta_direction} | None (if <30 training rows)

    Pred->>DB: UPSERT DailySnapshot
    Pred-->>API: {predictions (×32 + _direction per horizon), signal, model_weights, meta_model}
    API-->>Browser: 200 JSON
```

### 4.2 — Sentiment Fetch with LLM Synthesis and Freshness Decay

```mermaid
sequenceDiagram
    participant Pred as predictor.py
    participant SA as sentiment.py
    participant FB as finbert_sentiment.py
    participant IC as investing_com.py
    participant FMP as fmp.py
    participant MW as MarketWatch RSS
    participant LLM as llm_sentiment.py
    participant CAL as sentiment_calibrator.py
    participant DB as PostgreSQL

    Pred->>SA: fetch_all_sentiment(db, stock)

    par 18 sources (independent, each try/except)
        SA->>FB: alphavantage, stocktwits, yfinance_news, newsapi, reddit×4
        SA->>FB: google_trends, fear_greed, put_call_ratio, edgar_8k
        SA->>MW: MarketWatch RSS (4 feeds) — rule-scored
        SA->>IC: analyst_ratings, earnings, transcripts, insider, company_news
        SA->>FMP: fetch_fmp_grades_sentiment() — analyst grade changes
        SA->>FMP: fetch_fmp_social_sentiment() — Twitter+StockTwits aggregate
        SA->>FMP: fetch_fmp_news_sentiment() — news body text
    end
    SA->>DB: INSERT SentimentRecords (all sources)

    Note over SA,LLM: LLM runs last — synthesizes all above
    SA->>DB: SELECT recent SentimentRecords (last 7d)
    SA->>LLM: score_batch(headlines, symbol)
    LLM->>LLM: load Qwen2.5-7B (if not loaded)
    LLM-->>SA: (score, magnitude, reason)
    SA->>LLM: unload() — free ~14GB VRAM before ML training
    SA->>DB: INSERT SentimentRecord source="llm_analysis"

    Pred->>SA: get_aggregate_sentiment(db, stock_id, 7d)
    SA->>CAL: get_weights(db) — learned or defaults
    CAL-->>SA: {source: weight} dict
    SA->>DB: SELECT sentiment_records WHERE published_at > NOW()-7d
    Note over SA: For each record: w = base_weight × exp(-age_days / 3.0)
    Note over SA: 1-day-old → 72% weight · 3-day-old → 37% · 6-day-old → 13%
    SA-->>Pred: weighted_avg score, label, by_source dict
```

### 4.3 — Walk-Forward Validation (Fast + Deep)

```mermaid
sequenceDiagram
    participant Browser
    participant API as predictions.py
    participant Pred as predictor.py
    participant WF as walk_forward.py
    participant ML as linear/xgb/lgb (fast) or lstm/tx/cnn (deep)
    participant DB as PostgreSQL

    Note over Pred,WF: Fast path — runs automatically after each analysis
    Pred->>WF: _run_walk_forward_update(db, stock_id, df)
    loop For each fast model (linear, xgboost, lightgbm)
        alt wf_direction_accuracy IS NOT NULL AND trained_at < 7 days ago
            Note over Pred: Skip — fresh WF result already stored
        else
            Pred->>WF: validate(df, module, horizon_days=5, symbol, step_days=21)
            loop Slide 252d window, step 21d
                WF->>ML: module.train(train_df, 5, tag)
                WF->>ML: module.predict(train_df, 5, tag)
                WF->>WF: record direction_correct, pct_error
            end
            WF-->>Pred: {n_windows, mae, mape, direction_accuracy}
            Pred->>DB: UPDATE ModelRun SET wf_direction_accuracy, wf_mape, wf_n_windows
        end
    end

    Note over Browser,WF: Deep path — manual weekend trigger via UI button
    Browser->>API: POST /api/predictions/deep-walk-forward/{symbol}
    API->>WF: start_deep_wf_job(db_factory, stock_id, df, symbol, horizon_days=5)
    WF->>WF: spawn daemon thread → _run_deep_wf()
    WF-->>API: {job_id}

    loop Poll every 15 seconds
        Browser->>API: GET /api/predictions/deep-walk-forward/status/{job_id}
        API-->>Browser: {status, models: {lstm: "running", ...}}
    end

    Note over WF: Deep uses step_days=42 (2× fewer windows for speed)
    loop For each deep model (lstm, transformer, cnn_lstm)
        WF->>ML: validate(df, module, horizon_days=5, step_days=42)
        WF->>DB: UPDATE ModelRun SET wf_direction_accuracy, wf_mape, wf_n_windows
    end
    WF->>WF: _DEEP_WF_JOBS[job_id]["status"] = "complete"
```

### 4.4 — Optuna Hyperparameter Tuning

```mermaid
sequenceDiagram
    participant Browser
    participant API as predictions.py
    participant HT as hypertuner.py
    participant WF as _wf_mape() (inline)
    participant DB as PostgreSQL (model artifacts only)

    Browser->>API: POST /api/predictions/tune/{symbol} {model_type, horizon_days, n_trials}
    API->>HT: start_tune_job(df, symbol, model_type, horizon_days, n_trials=20)
    HT->>HT: spawn daemon thread → _run_tune()
    HT-->>API: {job_id}

    loop Poll every 5 seconds
        Browser->>API: GET /api/predictions/tune/status/{job_id}
        API-->>Browser: {status, trials_done, best_mape, best_params}
    end

    Note over HT: Thread runs Optuna study
    HT->>HT: build_tabular_features(df, horizon_days) → X, y
    loop n_trials times
        HT->>HT: trial.suggest_* → params dict
        HT->>WF: _wf_mape(X, y, model_type, params, n_windows=4)
        Note over WF: 4 sliding windows → quick OOS MAPE estimate
        WF-->>HT: [mape1, mape2, mape3, mape4]
        HT->>HT: return mean(mapes) as objective value
    end
    HT->>HT: study.best_params
    HT->>HT: write models_saved/{symbol}_{model}_{horizon}d_params.json
    HT->>HT: _TUNE_JOBS[job_id]["status"] = "complete"

    Note over HT: Next time model.train() is called:
    Note over HT: _load_tune_params() reads JSON → merges with defaults
    Note over HT: Optuna params silently override defaults if file exists
```

### 4.5 — Direction Classifier + Meta-Model

```mermaid
sequenceDiagram
    participant Pred as predictor.py
    participant Dir as direction_classifier.py
    participant Meta as meta_model.py
    participant SE as signal_engine.py
    participant DB as PostgreSQL

    Note over Pred,Dir: One classifier trained and predicted per horizon
    loop For each horizon
        Pred->>Dir: train(df, horizon_days, symbol)
        Note over Dir: Labels: UP if return > flat_band, DOWN if < -flat_band, else FLAT
        Note over Dir: flat_band: 1d=0.5%, 5d=1.0%, 21d=2.5%, 126d=5.0%
        Dir->>Dir: XGBClassifier(multiclass) → CalibratedClassifierCV(method='sigmoid')
        Note over Dir: Platt scaling — raw softmax outputs are overconfident, sigmoid calibration corrects
        Dir->>Dir: save {clf, le, feature_cols, is_calibrated} to models_saved/
        Dir-->>Pred: {accuracy, is_calibrated, n_train, class_counts}

        Pred->>Dir: predict(df, horizon_days, symbol)
        Dir->>Dir: predict_proba → [down_prob, flat_prob, up_prob]
        Dir->>Dir: entropy = -Σ(p × log(p)), confidence = 1 - entropy/max_entropy
        Dir-->>Pred: {up_prob, down_prob, flat_prob, direction, direction_confidence, is_calibrated}
        Note over Pred: Stored as predictions[horizon]["_direction"] — not shown in model loop
    end

    Note over Pred,Meta: Meta-model runs AFTER signal generation (needs component_scores)
    Pred->>SE: generate_and_store(...) → signal with component_scores
    Pred->>Meta: predict_meta(component_scores, regime, sentiment_score, dq_score, signal)
    Meta->>Meta: load _meta_model.pkl (if exists)
    Note over Meta: Falls back to None if <30 training rows or file absent
    Meta->>Meta: _build_feature_row: 8 score components/max + regime_int + dq + sentiment + signal_dir
    Meta-->>Pred: {predicted_return_pct, meta_direction} | None

    Note over Meta: Training (separate call, not shown):
    Note over Meta: train_meta_model(db): JOIN DailySnapshot + SignalOutcome → LightGBMRegressor
    Note over Meta: Saved to models_saved/_meta_model.pkl
```

### 4.6 — OHLC-Path Backtester Scoring

```mermaid
sequenceDiagram
    participant Startup as main.py startup
    participant BT as backtester.py
    participant DB as PostgreSQL

    Note over BT: Original scoring: compare closing price at target_date
    Note over BT: Problem: a signal with target=$105 on a stock that hit $106 intraday
    Note over BT: then closed at $104 would be scored as miss — but it WAS tradeable

    Note over BT: New scoring: full OHLC path between entry_date and target_date
    Startup->>BT: score_pending_outcomes(db)
    BT->>DB: SELECT signal_outcomes WHERE actual_price IS NULL AND target_date <= today
    loop For each pending outcome
        BT->>DB: SELECT stock_prices WHERE date BETWEEN entry_date AND target_date
        Note over BT: Gets all OHLCV bars in the window
        BT->>BT: max_high = max(bar.high for all bars)
        BT->>BT: min_low  = min(bar.low  for all bars)
        BT->>BT: actual   = bars[-1].close  (closing price at horizon)
        alt BUY signal
            BT->>BT: hit_target = max_high >= target_price
            BT->>BT: hit_stop   = min_low  <= stop_loss
        else SELL signal
            BT->>BT: hit_target = min_low  <= target_price
            BT->>BT: hit_stop   = max_high >= stop_loss
        end
        BT->>BT: return_pct = (actual - entry) / entry × 100
        BT->>DB: UPDATE signal_outcomes SET hit_target, hit_stop, return_pct, actual_price, scored_at
    end

    Note over BT: rescore_with_ohlc(db) — retroactive fix for all existing rows
    Note over BT: Same logic, runs on ALL scored outcomes not just new ones
    Note over BT: Called via POST /api/backtest/rescore-ohlc or manually
```

### 4.7 — Paper Trade Auto-Management

```mermaid
sequenceDiagram
    participant SE as signal_engine.py
    participant PT as paper_trading.py
    participant DB as PostgreSQL

    SE->>SE: _persist_signal() — signal committed to DB
    SE->>SE: signal_data["signal_db_id"] = signal_row.id

    alt signal is BUY or SELL
        SE->>DB: SELECT PaperTrade WHERE stock_id=X, is_open=true, direction=OPPOSITE
        alt opposite-direction trade exists
            SE->>PT: _close_trade(db, trade, current_price, "SIGNAL_REVERSED", now)
            PT->>DB: UPDATE PaperTrade SET exit_price, pnl_pct, pnl_dollars, is_open=false
        end

        SE->>DB: SELECT PaperTrade WHERE stock_id=X, is_open=true, direction=SAME
        alt no open trade in this direction
            SE->>PT: open_trade(db, signal_data, stock_id)
            PT->>DB: INSERT PaperTrade (entry=$current_price, size=$1000, shares=size/entry)
            Note over PT: stop_loss and target_price from signal_data
        else trade already open in same direction
            Note over SE: Skip — do not double-open
        end
    else HOLD or DNT
        Note over SE: No paper trade action
    end

    Note over PT,DB: check_and_close_trades() (periodic or /api/paper/check)
    PT->>DB: SELECT PaperTrade WHERE is_open=true
    loop For each open trade
        PT->>DB: SELECT StockPrice latest WHERE stock_id=X
        alt BUY and current ≤ stop_loss → STOP_HIT
        else BUY and current ≥ target_price → TARGET_HIT
        else SELL and current ≥ stop_loss → STOP_HIT
        else SELL and current ≤ target_price → TARGET_HIT
        else age ≥ 30 days → EXPIRED
        end
        PT->>PT: pnl_pct = (exit-entry)/entry × direction_sign
        PT->>PT: pnl_dollars = pnl_pct × position_size
        PT->>DB: UPDATE PaperTrade SET exit_price, exit_reason, pnl_pct, pnl_dollars, is_open=false
    end
```

### 4.8 — Market Overview Tab Load

```mermaid
sequenceDiagram
    participant Browser
    participant API as market.py
    participant MKO as market_overview.py
    participant yf as yfinance
    participant Poly as Polygon API
    participant DB as PostgreSQL

    Browser->>API: GET /api/market/slots
    API->>DB: SELECT market_tracker_slots (8 rows)
    API-->>Browser: [{slot_position, ticker, display_name}]

    loop For each configured slot
        Browser->>API: GET /api/market/quote/{ticker}
        API->>MKO: get_intraday(ticker)
        MKO->>yf: Ticker(ticker).history(period="1d", interval="5m")
        yf-->>MKO: OHLCV 5-min bars
        MKO-->>API: {current_price, day_change_pct, intraday:[{time,price}]}
        API-->>Browser: quote data
        Browser->>Browser: render mini Chart.js line chart
    end

    Browser->>API: GET /api/market/sectors
    API->>MKO: get_sector_performance()
    MKO->>yf: XLK,XLV,XLF... history(period="2d", interval="1d")
    MKO-->>Browser: [{symbol, name, change_pct, price}×11]

    Browser->>API: GET /api/market/movers
    API->>MKO: get_top_movers()
    MKO->>Poly: GET /v2/snapshot/.../gainers
    MKO->>Poly: GET /v2/snapshot/.../losers
    MKO-->>Browser: {gainers:[...], losers:[...]}

    Browser->>API: PUT /api/market/slots [{slot_position, ticker, display_name}]
    API->>DB: UPSERT market_tracker_slots
    API-->>Browser: {ok: true}
```

### 4.9 — Signal Scoring Engine (0–139)

```mermaid
sequenceDiagram
    participant Pred as predictor.py
    participant SE as signal_engine.py
    participant DB as PostgreSQL

    Pred->>SE: generate_and_store(db, stock, predictions_result, sentiment)

    Note over SE: Do-Not-Trade gate (checked first)
    SE->>SE: INSUFFICIENT_DATA? (<60 price rows)
    SE->>SE: STALE_DATA? (last price >5 trading days old)
    SE->>SE: EARNINGS_RISK? (earnings ≤3 days)
    SE->>SE: TOO_VOLATILE? (ATR/price >8% — hard block)
    Note over SE: ATR/price 5-8% = soft warning only, still tradeable
    SE->>SE: LOW_MODEL_AGREEMENT? (<3 valid models)
    SE->>SE: CONFLICTING_SIGNALS? (score 72-82 AND models split 50/50)

    alt DNT state triggered
        SE->>SE: _build_explanation() → plain-English reason from timing string
        SE->>DB: INSERT Signal with DNT state + explanation
        SE-->>Pred: DNT response (gray chart forecast still computed)
    else Normal scoring
        SE->>SE: score_price_magnitude(predictions) → 0-35 pts
        SE->>SE: score_model_agreement(predictions) → 0-15 pts
        SE->>SE: score_sentiment(sentiment) → 0-20 pts
        SE->>DB: SELECT technical_indicators (latest)
        SE->>SE: score_technical(indicators) → 0-25 pts
        SE->>DB: SELECT fundamentals WHERE stock_id=X
        SE->>SE: score_fundamental(fund) → 0-11 pts
        Note over SE: EPS(2)+PE(1)+D/E(2)+ROIC(2)+FCF_yield(2)+EV_EBITDA(2)
        SE->>SE: score_macro(macro) → 0-10 pts
        SE->>SE: score_insider(insider) → 0-8 pts
        SE->>SE: score_market_intel(intel) → 0-15 pts
        SE->>SE: total_score = sum → threshold 77/139 → BUY|HOLD|SELL
        SE->>SE: compute ATR-based entry/target/stop
        SE->>SE: compute 4 confidence dimensions
        Note over SE: model_conf(R²×direction) · data_conf(quality_score)<br/>signal_conf(score/139) · trade_conf(R/R quality)
        SE->>SE: _roll_up_confidence() → High|Medium|Low label
        Note over SE: High = avg≥0.74 AND min≥0.50 · Medium = avg≥0.55 · Low = else
        SE->>SE: check earnings_warning (4-7 days) — caps confidence at Medium
        SE->>SE: check high_volatility_warning (ATR/price 5-8%) — caps at Medium
        SE->>SE: _build_explanation(signal, component_scores, timing)
        Note over SE: Plain-English: "BUY: strong agreement on upside with large move..."
        SE->>DB: INSERT Signal record (score, levels, explanation, all 4 confidence dims)
        SE-->>Pred: {signal, score, levels, timing, explanation, 4×confidence,<br/>component_scores, atr_ratio, high_volatility_warning, earnings_warning, target_date, pct_change}
    end
```

---

## 5. Class & Interface Relationships

```mermaid
classDiagram
    class Stock {
        +int id
        +str symbol
        +str company_name
        +str sector
        +str industry
    }

    class StockPrice {
        +int id
        +int stock_id
        +date price_date
        +float open, high, low, close, adj_close
        +int volume
    }

    class TechnicalIndicator {
        +int id
        +int stock_id
        +date indicator_date
        +float sma_20, sma_50, sma_200
        +float ema_12, ema_26
        +float macd, macd_signal, macd_hist
        +float rsi_14
        +float bb_upper, bb_mid, bb_lower
        +float atr_14
    }

    class SentimentRecord {
        +int id
        +int stock_id
        +str source
        +float sentiment_score
        +float magnitude
        +str headline
        +str url
        +datetime published_at
    }

    class Fundamental {
        +int id
        +int stock_id
        +float pe_ratio, forward_pe
        +float eps, eps_growth
        +float revenue_growth, profit_margin
        +float debt_to_equity
        +float market_cap, dividend_yield
        +date next_earnings_date
        +dict raw_data  // FMP: roicTTM, fcfYieldTTM, evToEbitdaTTM...
    }

    class ModelRun {
        +int id
        +int stock_id
        +str model_type
        +str horizon
        +float mae, rmse, r2, mape
        +bool is_active
        +float wf_direction_accuracy  // walk-forward out-of-sample
        +float wf_mape
        +int wf_n_windows
        +str market_regime            // regime when this run was trained
        +dict feature_importance_json // full importance dict (xgb/lgbm)
        +dict tune_params             // Optuna best params used (if any)
    }

    class Signal {
        +int id
        +int stock_id
        +str signal  // BUY|HOLD|SELL|DNT_STATE
        +int score   // 0-139
        +str market_regime
        +float model_confidence
        +float data_confidence
        +float signal_confidence
        +float trade_setup_confidence
        +float current_price, target_price, stop_loss
        +float risk_reward
        +str confidence  // High|Medium|Low
        +str timing
        +str explanation  // plain-English reason (computed, not stored)
        +dict component_scores
        +bool earnings_warning
    }

    class PaperTrade {
        +int id
        +int signal_id  // FK → signals
        +int stock_id
        +str symbol
        +str direction  // BUY|SELL
        +datetime opened_at
        +float entry_price
        +float position_size  // default $1,000
        +float shares         // position_size / entry_price
        +float stop_loss
        +float target_price
        +datetime closed_at
        +float exit_price
        +str exit_reason  // STOP_HIT|TARGET_HIT|EXPIRED|SIGNAL_REVERSED|MANUAL
        +float pnl_pct
        +float pnl_dollars
        +bool is_open
    }

    class SignalOutcome {
        +int id
        +int signal_id          // FK → signals (CASCADE)
        +int stock_id           // FK → stocks (CASCADE)
        +str symbol
        +str signal_value       // BUY|SELL (HOLD/DNT not tracked)
        +float score            // signal score at time of generation
        +datetime generated_at
        +int horizon_days       // always 5 (short horizon)
        +float entry_price
        +float target_price     // stored from signal for OHLC hit_target check
        +float stop_loss        // stored from signal for OHLC hit_stop check
        +date target_date       // concrete date when horizon expires (generated_at + 5d)
        +float actual_price_at_horizon
        +bool hit_target        // BUY: max(high) >= target, SELL: min(low) <= target
        +bool hit_stop          // BUY: min(low) <= stop,   SELL: max(high) >= stop
        +float return_pct       // (actual_close - entry) / entry × 100
        +bool actual_in_bounds  // whether actual landed inside prediction CI
        +datetime scored_at     // when score_pending_outcomes() filled this row
    }

    class DailySnapshot {
        +int id
        +int stock_id
        +str symbol
        +date run_date
        +str signal
        +int score
        +str market_regime
        +str confidence
        +float current_price, target_price, stop_loss, risk_reward
        +float sentiment_score
        +dict model_predictions
        +int score_price_magnitude, score_model_agreement
        +int score_sentiment, score_technical
        +int score_fundamental, score_macro
        +int score_insider, score_market_intel
        +float model_confidence, data_confidence
        +float signal_confidence, trade_setup_confidence
    }

    class MarketTrackerSlot {
        +int id
        +int slot_position  // 0-7
        +str ticker         // null = empty slot
        +str display_name
        +datetime updated_at
    }

    class AnalysisJob {
        +int id
        +str job_id
        +str status  // pending|running|complete|failed
        +datetime created_at
    }

    Stock "1" --> "many" StockPrice
    Stock "1" --> "many" TechnicalIndicator
    Stock "1" --> "many" SentimentRecord
    Stock "1" --> "1" Fundamental
    Stock "1" --> "many" Signal
    Stock "1" --> "many" ModelRun
    Signal "1" --> "1" SignalOutcome
    Signal "1" --> "many" PaperTrade
    Stock "1" --> "many" DailySnapshot
    Stock "1" --> "many" PaperTrade
```

### ML Model Protocol (duck-typed)

```mermaid
classDiagram
    class BaseMLModel {
        <<interface>>
        +train(df: DataFrame, horizon_days: int, symbol: str) dict
        +predict(df: DataFrame, horizon_days: int, symbol: str) dict
        +_get_model_path(symbol: str, horizon_days: int) Path
    }

    class LinearModel { +pipeline: Pipeline }
    class LSTMModel { +model: nn.Module; +scaler: MinMaxScaler; +device: torch.device }
    class TransformerModel { +model: nn.Module; +scaler: MinMaxScaler }
    class CNNLSTMModel { +model: nn.Module; +scaler: MinMaxScaler }
    class XGBoostModel { +model: XGBRegressor; +feature_importance_json: dict; +tune_params: dict }
    class LightGBMModel { +model: LGBMRegressor; +feature_importance_json: dict; +tune_params: dict }
    class NaiveLastClose { +baseline (no training) }
    class NaiveMA20 { +baseline (no training) }
    class DirectionClassifier { +clf: CalibratedClassifierCV; +le: LabelEncoder; +flat_band: float }
    class MetaModel { +model: LGBMRegressor; +min_training_rows: int = 30 }

    BaseMLModel <|.. LinearModel
    BaseMLModel <|.. LSTMModel
    BaseMLModel <|.. TransformerModel
    BaseMLModel <|.. CNNLSTMModel
    BaseMLModel <|.. XGBoostModel
    BaseMLModel <|.. LightGBMModel
    BaseMLModel <|.. NaiveLastClose
    BaseMLModel <|.. NaiveMA20
    BaseMLModel <|.. DirectionClassifier
    BaseMLModel <|.. MetaModel
```

---

## 6. Cross-Cutting Concerns

### Logging

- Python `logging` module; each service module gets `logger = logging.getLogger(__name__)`
- Uvicorn access logs enabled by default; WARNING+ visible in console
- No structured logging / log aggregator (stdout only)

### Authentication / Authorization

- No user auth on the API (single-user local app)
- E*TRADE uses OAuth 1.0a via `rauth`; production keys (`ETRADE_SANDBOX=false`); tokens persisted to `etrade_token.json`

### Caching

| Cache | TTL | Location |
|---|---|---|
| FRED macro snapshot | 4 hours | Module-level dict + timestamp |
| EDGAR insider summary | 4 hours | Module-level dict per ticker |
| EDGAR 8-K events | 4 hours | Module-level dict per ticker |
| Market intel | 4 hours | Module-level dict per ticker |
| Market regime | 4 hours | `regime_detector._REGIME_CACHE` — shared across all stocks in a run |
| FMP responses | 4h / 12h / 24h / 1w | `fmp._CACHE` dict per endpoint |
| Investing.com RSS | 15 minutes | `investing_com._CACHE` per URL |
| MarketWatch RSS | 15 minutes | `sentiment._MW_CACHE` per URL |
| Intraday quotes | 5 minutes | `market_overview._CACHE` |
| Top movers (Polygon) | 10 minutes | `market_overview._CACHE` |
| Sector ETF performance | 5 minutes | `market_overview._CACHE` |
| Sentiment calibrator weights | 24 hours | `sentiment_calibrator._CACHE` |
| Walk-forward results | 7 days | `ModelRun.wf_*` columns in DB |
| Interval calibration scales | 6 hours | `interval_calibrator._SCALE_CACHE` |

All in-process caches are Python dicts — lost on restart. WF results and interval calibration scales persist to DB. Optuna best params persist to JSON files in `models_saved/`.

### Two-Tier Volatility Handling

ATR/price ratio controls how extreme volatility is treated:

| ATR/price ratio | Behaviour | Why |
|---|---|---|
| ≤ 5% | Normal — no warning | Position sizing works as expected |
| 5–8% | **Soft warning** — `high_volatility_warning=true`, confidence capped at Medium | Tradeable but stops must be wider; user should be aware |
| > 8% | **Hard block** — `TOO_VOLATILE` Do-Not-Trade state | Position sizing formula breaks down; stop loss would be unrealistically large |

**Why two tiers:** The original 6% hard cutoff was too conservative — high-beta stocks often exceed 6% during normal markets. Rather than always blocking them, the 5-8% tier preserves the signal while clearly communicating the elevated risk. Only truly un-tradeable situations (>8%) hard-block.

### Regime-Aware Model Weighting (v6)

Weights are computed in `model_weighter.get_weights(db, stock_id, horizon, current_regime)` as:

```
score(model) = (1 / mean_MAE) × wf_direction_accuracy² × regime_multiplier
```

- `mean_MAE` — average training MAE over the last 20 runs for this model/stock/horizon
- `wf_direction_accuracy` — fraction of walk-forward windows where direction was correct (0–1); defaults to 0.5 when no WF result exists
- **`regime_multiplier`** — `1.5` if any of the model's recent runs were trained while the market was in the same regime as today; `1.0` otherwise
- Squaring direction accuracy amplifies differences: 0.7² = 0.49 vs 0.5² = 0.25

**Why regime boosting:** A model trained during `high_volatility` should be preferred when the market is currently volatile. The 1.5× multiplier means a regime-matched model with identical MAE/WF gets 50% more weight — enough to matter without making it the only voice.

**Why store `market_regime` on every `ModelRun`:** The regime at training time is the label for "where was this model tested." Keeping it in the DB means the weighter can check at query time, without re-running regime detection historically.

### Horizon-Specific Feature Sets

`build_tabular_features(df, horizon_days)` applies these exclusions:

| Horizon | Excluded feature groups | Rationale |
|---|---|---|
| ≤ 1 day | Macro + Insider + Fundamental + Market Intel | These slow-moving data sources add noise to next-day predictions; price + technicals dominate |
| ≤ 5 days | Macro (FRED) + Insider (EDGAR) | FRED series change monthly; insider filings lag by days — irrelevant at 5d horizon |
| ≤ 21 days | Macro (FRED) only | Insider data (60d buy count) becomes relevant; macro still too slow |
| 126 days | None | All features included; macro fundamentals matter over 6-month horizon |

VIX and sector performance are always included (short-term relevant regardless of horizon).

**Why this matters:** Including FRED macro columns (T10Y2Y, FEDFUNDS, CPI etc.) in 1-day models inflates feature count without adding signal, which both slows training and adds noise that tree models can mistakenly rely on. Excluding them improves OOS direction accuracy at short horizons without any code complexity.

### Direction Classifier + Platt Calibration

`direction_classifier.py` trains an XGBoost multiclass model (UP/DOWN/FLAT) with CalibratedClassifierCV wrapping for Platt scaling.

**Why Platt scaling:** Raw XGBoost softmax outputs are overconfident — "90% UP" rarely means 90% of the time. Platt scaling fits a sigmoid function on the validation fold outputs to recover a well-calibrated probability. After calibration, "70% UP" should be correct ≈ 70% of the time, making the probabilities suitable for risk-weighted position sizing.

**Why three classes instead of binary:** A stock moving +0.3% is not meaningfully "UP" for a 5-day trade but a binary classifier would label it as such. The FLAT band (1% for 5d, 2.5% for 21d) filters out noise trades where the directional signal isn't actionable.

**Entropy-based confidence:** `direction_confidence = 1 - entropy / log(3)` gives 0 when all three classes are equally likely and 1 when the model is certain. This is a natural measure of how "peaked" the probability distribution is.

### Feature Importance Tracking

XGBoost and LightGBM models now return:
- `top_features` — top 10 features by importance (stored in `ModelRun.hyperparameters` for backward compat)
- `feature_importance_json` — full dict of all features → importance scores (stored in `ModelRun.feature_importance_json`)

**Why full JSON:** Top-10 is sufficient for display, but the full importance dict enables future analysis of which features are driving model behaviour across regimes, horizons, and symbols. It's cheap to store as JSONB and can be queried without re-training.

### Optuna Hyperparameter Tuning

`hypertuner.py` uses a WF-MAPE objective: instead of a random train/test split, each Optuna trial runs 4 sliding walk-forward windows and minimises the average OOS MAPE.

**Why WF as the objective:** A random split can be gamed by models that memorise recent volatility clusters. A sliding-window objective cannot — it forces the model to generalise across time, which is the actual deployment condition.

**Why not tune every run:** Tuning is expensive (20 trials × 4 WF windows = 80 model fits). It's triggered manually via the UI (POST /tune/{symbol}) and saves its result to `models_saved/{symbol}_{model}_{horizon}d_params.json`. On subsequent training runs, the best params are loaded automatically and merged with defaults. The separation keeps normal analysis fast while letting the user invest time in tuning when it matters.

### Meta-Model Stacking

`meta_model.py` trains a LightGBM regressor on:
- 8 component scores (normalised by their max)
- Market regime (integer encoded)
- Data quality score
- Sentiment score
- Signal direction (BUY=1, SELL=-1)

Target: `SignalOutcome.return_pct` — the actual realised return at the 5-day horizon.

**Why stacking on component scores:** The 0-139 score aggregates everything into one number. But the interaction between, say, "high sentiment + bear regime" might historically predict lower returns than the raw score suggests. A meta-model captures these nonlinear cross-component interactions as outcome data accumulates.

**Why wait for ≥30 outcomes:** The meta-model returns `None` until 30 scored outcomes exist. This prevents the model from being trained on noise (5-10 outcomes) and producing misleading predictions early in the system's life.

**Why run after signal, not before:** The component scores are only finalised once `signal_engine.generate_and_store()` has run and returned the full `signal` dict. Running meta-model after that avoids duplicating the scoring logic.

### Deep Walk-Forward (Manual Weekend Trigger)

LSTM, Transformer, and CNN-LSTM walk-forward validation runs as an in-process background thread:

- Uses `step_days=42` (2 months) instead of 21, halving the number of windows (~11 vs ~23 for a 2-year dataset) to make the overnight run feasible
- Each model takes 20-40 min on the RTX 4090; three models total = 1-2 hours
- Job tracking via module-level `_DEEP_WF_JOBS` dict; results survive only as long as the server process is running
- On completion, `wf_direction_accuracy`, `wf_mape`, and `wf_n_windows` are written to the latest active `ModelRun` for each deep model
- The UI "Deep WF (Weekend)" button polls every 15 seconds and shows per-model status

**Why a separate manual trigger:** Deep model WF is the most expensive operation in the system (~1-2 hours for 3 models × 1 stock). Making it a deliberate weekend action prevents it from blocking analysis runs or consuming the GPU mid-week. Once results are in the DB, the regime-aware model weighter automatically uses `wf_direction_accuracy` for deep models going forward.

### Prediction Interval Calibration

`interval_calibrator.get_scale(db, model_type, horizon)` returns a multiplicative scale factor applied to every model's `[lower_bound, upper_bound]` before being sent to the client:

```
scale = TARGET_COVERAGE (0.80) / actual_coverage_fraction
```

- Bounds are scaled **symmetrically around the predicted price** — the centre does not move
- `actual_coverage` = fraction of past predictions where `lower_bound ≤ actual_price ≤ upper_bound`
- Scale clamped to `[0.5, 3.0]`; returns `1.0` (no change) until at least 50 scored predictions exist
- Calibration results are cached 6 hours per `(model_type, horizon)` key
- `actual_in_bounds` is stored on each `Prediction` row by `record_coverage()` as outcomes are scored
- Current scales are visible at `GET /api/backtest/calibration/scales`

**Why:** Models tend to output overconfident prediction intervals (bounds too tight). Empirical calibration corrects this automatically as outcome data accumulates, targeting 80% CI coverage. A `scale > 1` means bounds are being widened; `< 1` means they are being narrowed.

### Backtester: OHLC Path vs. Close-Only Scoring

Original scoring compared the closing price at `target_date` to `target_price` and `stop_loss`. This understates hit rates because a BUY signal with `target=$105` on a stock that hit `$106.50` intraday then closed at `$103.80` would be scored as a miss — even though the target was fully reachable by a market order.

New OHLC-path scoring uses every candle between `entry_date` and `target_date`:

```
BUY:  hit_target = max(high[entry..target]) >= target_price
      hit_stop   = min(low[entry..target])  <= stop_loss
SELL: hit_target = min(low[entry..target])  <= target_price
      hit_stop   = max(high[entry..target]) >= stop_loss
```

`return_pct` still uses the closing price at `target_date` (actual exit P&L), not the intraday extreme.

`rescore_with_ohlc(db)` retroactively fixes all existing rows. Exposed via `POST /api/backtest/rescore-ohlc`.

### Sentiment Freshness Decay (v4)

Each sentiment record's effective weight is multiplied by an exponential decay:

```
freshness = exp(-age_days / τ)    where τ = 3.0 days
```

| Age | Freshness multiplier |
|---|---|
| 0 days (today) | 100% |
| 1 day | 72% |
| 3 days (τ) | 37% |
| 6 days | 13% |
| 7 days (window limit) | 10% |

Records without a `published_at` timestamp are treated as 3.5 days old (≈ 31% weight).

### VRAM Management (RTX 4090)

| Phase | GPU Memory Usage |
|---|---|
| Idle | ~0 GB |
| FinBERT scoring (during fetch) | ~1 GB — stays loaded |
| Qwen2.5-7B-Instruct (during sentiment) | ~14 GB — loaded, then `unload()` immediately after |
| LSTM / Transformer / CNN-LSTM training | ~2–6 GB — loaded per model run |
| XGBoost CUDA | ~0.5 GB |
| XGBoost direction classifier | ~0.5 GB — same device, overlaps with regression runs |

**Rule:** `llm_sentiment.unload()` is always called after `fetch_llm_sentiment()` before the ML training phase begins.

**Deep WF on weekends:** All three deep models run sequentially in the background thread. VRAM is released between models as PyTorch tensors go out of scope.

### FMP API Budget

- Daily limit: 240 calls (250 cap minus 10 safety buffer)
- `_charge(n)` deducts before each request; returns `False` if exhausted
- All responses cached to avoid re-charging on repeated lookups
- 403 responses indicate endpoint not covered by current API plan — handled gracefully (returns empty, no crash)

### Error Handling / Resilience

- **Sentiment sources:** Each wrapped in `try/except Exception`; one failure never blocks others
- **LLM:** `is_available()` checks model path exists; `load()` failure returns `False` → skips LLM source
- **Market features:** Missing API keys or fetch errors → skip enrichment columns silently; `NaN` forward-filled
- **ML models:** Each wrapped in try/except; failed models return `{"error": "..."}` so the ensemble continues
- **Direction classifier:** Wrapped in try/except per horizon; failure logs at DEBUG, result omitted from response (not fatal)
- **Meta-model:** Returns `None` gracefully if pkl absent, <30 training rows, or predict fails
- **Walk-forward:** Wrapped in `try/except`; failure logged at DEBUG, does not block signal generation
- **Deep WF job:** Each deep model wrapped independently; one failure doesn't cancel remaining models
- **Optuna tuning:** `ImportError` caught if optuna not installed; returns `{"status": "error", "error": "optuna not installed..."}`
- **Paper trade hook:** Wrapped in `try/except`; failure logged at DEBUG, does not block signal persistence
- **Signal fallbacks:** Missing FRED/EDGAR/Intel → neutral scores (macro=5.0, insider=4.0, intel=7.5)
- **DNT states:** Return early with informational response; chart still renders a gray dashed forecast line from model averages; explanation field always populated

### Startup Idempotent Migrations

`main.py` runs on every startup in this order:

```
Base.metadata.create_all(bind=engine)          ← create new tables (paper_trades, etc.)
_MIGRATION_SQL (all IF NOT EXISTS ALTER TABLE):
  signals:       + market_regime, model_confidence, data_confidence,
                   signal_confidence, trade_setup_confidence,
                   data_quality_score, data_quality_flags
  daily_analysis_snapshot: + market_regime, data_quality_score,
                   model_confidence, data_confidence,
                   signal_confidence, trade_setup_confidence
  predictions:   + actual_in_bounds
  model_runs:    + wf_direction_accuracy, wf_mape, wf_n_windows
  model_runs:    + market_regime, feature_importance_json, tune_params  ← v6 additions
DROP VIEW IF EXISTS v_daily_analysis
CREATE OR REPLACE VIEW v_daily_analysis ...    ← rebuilt every restart (always current)
backfill_signal_outcomes()    ← creates SignalOutcome rows for any historical BUY/SELL
                                 signals that predate the backtester wiring (safe/idempotent)
score_pending_outcomes()      ← fills actual_price, hit_target, hit_stop, return_pct
                                 (now using OHLC path)
asyncio.create_task(_daily_scoring_loop())     ← background loop, runs every 24h
```

---

## 7. Canonical File Map

```
E:\git\StockTracker\
│
├── main.py                              # FastAPI app, router includes, startup migrations
├── requirements.txt                     # All pip dependencies (optuna: manual install)
├── .env                                 # Runtime secrets (never commit)
├── etrade_token.json                    # E*TRADE OAuth tokens (runtime)
├── ARCHITECTURE.md                      # This document
│
├── models_saved\                        # Trained model artifact store
│   ├── {SYMBOL}_{model}_{horizon}d.{pt|pkl}    # regression + direction classifier models
│   ├── {SYMBOL}_direction_{horizon}d.pkl        # direction classifier (XGB + Platt)
│   ├── {SYMBOL}_{model}_{horizon}d_params.json  # Optuna best params (per symbol×model×horizon)
│   └── _meta_model.pkl                          # meta-model stacking (LightGBM)
│
└── app\
    ├── config.py                        # Settings(BaseSettings): db, APIs, llm_model_path, fmp_api_key
    ├── database.py                      # engine, SessionLocal, Base, get_db()
    │
    ├── api\
    │   ├── stocks.py                    # GET / | POST /{sym}/fetch | GET /{sym}/prices | sentiment
    │   ├── predictions.py               # POST /analyze | POST /deep-walk-forward/{sym}
    │   │                                # GET /deep-walk-forward/status/{job_id}
    │   │                                # POST /tune/{sym} | GET /tune/status/{job_id}
    │   │                                # GET /{sym}/history
    │   ├── watchlist.py                 # CRUD + fetch-all + analyze-all + batch-status + summary
    │   ├── etrade.py                    # status | authorize | verify | quote | portfolio
    │   ├── backtest.py                  # summary | recent | {symbol} | backfill | score-pending
    │   │                                # POST /rescore-ohlc | GET /calibration/scales
    │   ├── market.py                    # slots GET/PUT | quote/{ticker} | movers | sectors
    │   └── paper_trading.py             # positions | history | stats | close/{id} | check
    │
    ├── models\
    │   ├── stock.py                     # Stock ORM (master ticker table)
    │   ├── price.py                     # StockPrice ORM (OHLCV — high/low used for OHLC scoring)
    │   ├── indicator.py                 # TechnicalIndicator ORM
    │   ├── sentiment.py                 # SentimentRecord ORM (source, score, magnitude, url)
    │   ├── fundamental.py               # Fundamental ORM (raw_data JSONB stores FMP TTM metrics)
    │   ├── model_run.py                 # ModelRun ORM (+wf_* +market_regime
    │   │                                #   +feature_importance_json +tune_params)
    │   ├── prediction.py                # Prediction ORM (+actual_in_bounds)
    │   ├── signal.py                    # Signal ORM (BUY/HOLD/SELL/DNT + levels + 4-confidence)
    │   ├── signal_outcome.py            # SignalOutcome ORM — OHLC path fields:
    │   │                                #   hit_target/hit_stop via candle extremes, not close
    │   ├── watchlist.py                 # WatchlistItem ORM
    │   ├── daily_snapshot.py            # DailySnapshot ORM + v_daily_analysis view DDL
    │   ├── analysis_job.py              # AnalysisJob + AnalysisJobItem ORM (batch job tracking)
    │   ├── market_tracker.py            # MarketTrackerSlot ORM (8 configurable intraday trackers)
    │   └── paper_trade.py               # PaperTrade ORM (ledger: entry/exit/P&L/reason)
    │
    ├── services\
    │   ├── predictor.py                 # run_full_analysis(): regime detection → 32 models →
    │   │                                #   direction classifier per horizon → WF update →
    │   │                                #   regime-aware weights → signal → meta-model → snapshot
    │   ├── signal_engine.py             # generate_and_store() — 0-139 score, two-tier volatility,
    │   │                                #   4-dim confidence, explainability, paper trade hook
    │   ├── walk_forward.py              # validate() fast (21d step); start_deep_wf_job() background
    │   │                                #   thread for lstm/transformer/cnn_lstm (42d step)
    │   ├── hypertuner.py                # start_tune_job() background thread; Optuna WF-MAPE objective
    │   │                                #   saves best params JSON; get_tune_status() poll
    │   ├── paper_trading.py             # open_trade(), check_and_close_trades(), get_stats()
    │   ├── market_features.py           # enrich(df) — VIX, sector, FRED, EDGAR, intel, FMP beat-rate
    │   ├── data_fetcher.py              # get_or_create_stock(), fetch_prices_yfinance()
    │   ├── indicators.py                # compute_and_store_indicators()
    │   ├── sentiment.py                 # fetch_all_sentiment() 19 sources + freshness decay
    │   ├── sentiment_calibrator.py      # get_weights(db) — learned or hand-tuned defaults
    │   ├── llm_sentiment.py             # Qwen2.5-7B load()/unload()/score_batch() — GPU singleton
    │   ├── investing_com.py             # 5 RSS feeds: analyst/earnings/transcripts/insider/company
    │   ├── fmp.py                       # FMP API: grades/surprises/social/metrics/transcripts/news
    │   ├── market_overview.py           # get_intraday(), get_top_movers(), get_sector_performance()
    │   ├── fundamentals.py              # fetch_and_store() — yfinance + FMP TTM → raw_data JSONB
    │   ├── fred.py                      # get_fred_dataframe(), get_macro_snapshot()
    │   ├── edgar.py                     # get_insider_summary(), get_recent_8k_events()
    │   ├── market_intel.py              # get_market_intel()
    │   ├── backtester.py                # OHLC-path score_pending_outcomes(); rescore_with_ohlc();
    │   │                                #   backfill_signal_outcomes(); get_summary() score-bucket
    │   ├── regime_detector.py           # detect_regime() → bull|bear|volatile|sideways|rate_shock
    │   │                                #   4h cache, shared across all stocks in a batch run
    │   ├── model_weighter.py            # get_weights(): (1/MAE) × wf_dir_acc² × regime_boost(1.5×)
    │   ├── interval_calibrator.py       # get_scale(model, horizon); apply(); TARGET_COVERAGE=80%
    │   ├── data_quality.py              # DataQualityReport: gaps, staleness, row count
    │   ├── etrade.py                    # start_auth(), complete_auth(), get_quote(), get_portfolio()
    │   └── finbert_sentiment.py         # score(text) → (compound, confidence); VADER fallback
    │
    ├── ml\
    │   ├── features.py                  # build_sequence_features(), build_tabular_features(horizon_days)
    │   │                                #   horizon-specific exclusions: macro/insider/fundamental/intel
    │   ├── linear.py                    # Ridge + PolynomialFeatures (shared tabular features)
    │   ├── lstm.py                      # PyTorch LSTM (hidden=128, layers=2, seq_len=60)
    │   ├── transformer.py               # PyTorch Transformer (d_model=128, heads=4, layers=4)
    │   ├── cnn_lstm.py                  # Conv1d(64) → Conv1d(64) → LSTM(128)
    │   ├── xgboost_model.py             # XGBRegressor (n=500, CUDA); loads Optuna params;
    │   │                                #   returns feature_importance_json
    │   ├── lightgbm_model.py            # LGBMRegressor (n=1500, GPU→CPU); same Optuna pattern
    │   ├── direction_classifier.py      # XGBClassifier(multiclass) + CalibratedClassifierCV(Platt)
    │   │                                #   per-horizon flat bands; entropy confidence
    │   ├── meta_model.py                # LightGBM: component_scores + regime → return_pct
    │   │                                #   trains on JOIN(DailySnapshot, SignalOutcome)
    │   │                                #   falls back gracefully until ≥30 scored outcomes
    │   ├── naive_last_close.py          # Last-close carry-forward baseline
    │   └── naive_ma_20.py               # 20-day moving average baseline
    │
    └── static\
        ├── index.html                   # SPA shell (6 tabs); Deep WF + Tune buttons;
        │                                #   advancedStatus status bar
        ├── css\
        │   └── style.css                # Dark theme, signal badges, tracker grid, paper trading styles
        └── js\
            └── app.js                   # Tab routing, Chart.js, batch polling;
                                         #   direction classifier cards (one per horizon, purple border);
                                         #   meta-model panel in signal card;
                                         #   runDeepWalkForward() + _pollDeepWf() (15s interval);
                                         #   runTuneHyperparams() + _pollTune() (5s interval)
```

---

## 8. Top Hot Paths

### Path 1 — Single Stock Full Analysis

```
Browser: "Run Predictions" button
  → POST /api/predictions/analyze {symbol, models, horizons}
  → predictor.run_full_analysis()
    → data_fetcher.get_price_dataframe()
    → market_features.enrich()
      → fred.get_fred_dataframe()
      → edgar.get_insider_summary() + get_recent_8k_events()
      → market_intel.get_market_intel()
      → fmp.compute_beat_rate()
    → fundamentals.fetch_and_store()
    → sentiment.get_aggregate_sentiment()
      → sentiment_calibrator.get_weights()
      → exp(-age_days/3.0) freshness decay applied per record
    → regime_detector.detect_regime()  ← NEW: runs once, 4h cached
      returns: "bull_trend" | "bear_trend" | "high_volatility" | ...

    → [per horizon × 4]
        model_weighter.get_weights(db, stock_id, horizon, current_regime)
          → score = (1/mae) × wf_dir_acc² × regime_boost(1.5×)
        direction_classifier.train(df, horizon_days, symbol)
          → XGBClassifier multiclass + CalibratedClassifierCV(Platt)
        direction_classifier.predict(df, horizon_days, symbol)
          → {up_prob, down_prob, flat_prob, direction, direction_confidence}
          → stored as predictions[horizon]["_direction"]

      → [per model × 8] ml/{model}.train(df, horizon_days, symbol)
          → build_tabular_features(df, horizon_days)  ← horizon-specific columns
          → loads Optuna params from JSON if available (xgb/lgbm only)
          → returns feature_importance_json (full dict)
        ml/{model}.predict(df, horizon_days, symbol)
        INSERT ModelRun(market_regime, feature_importance_json, tune_params)

    → _run_walk_forward_update()  ← fast models only, skip if fresh in DB
    → model_weighter.get_weights(..., current_regime)
    → signal_engine.generate_and_store() → 0-139 → BUY/HOLD/SELL or DNT
    → meta_model.predict_meta(component_scores, current_regime, ...)
      → returns {predicted_return_pct, meta_direction} or None
    → DB: UPSERT DailySnapshot
  ← 200 {predictions (×32 + _direction per horizon), signal, model_weights, meta_model}
  → Browser: signal card (score/139, meta-model panel) + direction cards + regression cards
```

### Path 2 — Sentiment Fetch (19 Sources + Freshness Decay + LLM)

```
POST /api/stocks/{symbol}/fetch
  → sentiment.fetch_all_sentiment(db, stock)
    Par (18 sources):
      alphavantage, stocktwits, yfinance_news, newsapi
      reddit×4, google_trends, fear_greed, put_call_ratio, edgar_8k
      marketwatch×4 (RSS feeds — rule-scored by headline)
      investing_com×5 (analyst/earnings/transcripts/insider/company)
      fmp_analyst (grade changes → _score_analyst rules)
      fmp_social (Twitter+StockTwits bullish ratio → −1..1)
      fmp_news (news body text → FinBERT scored)
    Sequential (always last):
      llm_sentiment.score_batch()
        → Qwen2.5-7B loads from D:\languagemodels\base_models\QwenQwen2.5-7B-Instruct
        → Single inference call: all headlines numbered in prompt
        → JSON response: {score, reason}
        → unload() → free ~14GB VRAM
  → 19 SentimentRecords inserted to DB

  get_aggregate_sentiment():
    For each record: w = source_weight × exp(-age_days / 3.0)
    Older articles decay exponentially; 6-day-old news ≈ 13% weight of today's
```

### Path 3 — Walk-Forward Validation (Fast Auto / Deep Manual)

```
FAST (automatic, post-analysis):
  predictor._run_walk_forward_update(db, stock_id, df)
    For each fast model (linear, xgboost, lightgbm):
      Check ModelRun: wf_direction_accuracy SET AND trained_at < 7 days ago?
        → Yes: skip (fresh result in DB)
        → No:  walk_forward.validate(df, module, horizon_days=5, step_days=21)
          Sliding window (252d train, 21d step, ~23 windows per 2yr dataset):
            train → predict → direction_correct + pct_error
          Aggregate: direction_accuracy, MAPE
          UPDATE ModelRun.wf_direction_accuracy, wf_mape, wf_n_windows

DEEP (manual, weekend button):
  Browser: POST /api/predictions/deep-walk-forward/{symbol}
    walk_forward.start_deep_wf_job(db_factory, stock_id, df, symbol)
      spawn daemon thread → _run_deep_wf()
    ← {job_id}
  Browser: polls GET /api/predictions/deep-walk-forward/status/{job_id} every 15s

  Background thread:
    For each deep model (lstm, transformer, cnn_lstm):
      walk_forward.validate(df, module, horizon_days=5, step_days=42)  ← ~11 windows
      UPDATE ModelRun.wf_direction_accuracy, wf_mape, wf_n_windows
    job status → "complete", elapsed_s recorded

  model_weighter uses stored accuracy on next analysis run:
    weight ∝ (1/mae) × direction_accuracy² × regime_boost
    Deep model calling direction correctly 70% vs 50%: 2× weight advantage
```

### Path 4 — Optuna Hyperparameter Tuning

```
Browser: "Tune Hyperparams" button (Single Stock tab)
  → POST /api/predictions/tune/{symbol} {model_type:"xgboost", horizon_days:5, n_trials:20}
  → hypertuner.start_tune_job(df, symbol, "xgboost", 5, 20)
    spawn daemon thread → _run_tune()
  ← {job_id}
  Browser: polls GET /api/predictions/tune/status/{job_id} every 5s

Background thread:
  build_tabular_features(df, horizon_days) → X, y
  optuna.create_study(direction="minimize")
  For each of 20 trials:
    params = _xgb_search_space(trial)  ← n_estimators, lr, max_depth, subsample...
    mapes = _wf_mape(X, y, "xgboost", params, n_windows=4)
    return mean(mapes)  ← OOS objective, not train error
  study.best_params saved to models_saved/AAPL_xgboost_5d_params.json
  job status → "complete", best_mape reported

Next ml/xgboost_model.train() call:
  _load_tune_params(symbol, horizon_days) → loads JSON or {}
  params = {**_DEFAULT_PARAMS, **tune_params}  ← tuned overrides defaults silently
```

### Path 5 — Paper Trade Auto-Management

```
Every BUY or SELL signal → signal_engine._persist_signal():
  1. Check for open trade in OPPOSITE direction
     → Found: _close_trade("SIGNAL_REVERSED") at current DB price
  2. Check for open trade in SAME direction
     → Found: skip (no double-open)
     → Not found: open_trade(signal_data, stock_id)
        → PaperTrade(entry=current_price, size=$1000, shares=size/entry,
                     stop_loss=signal.stop_loss, target_price=signal.target_price)

Periodic check (manual trigger or /api/paper/check):
  → All open trades checked vs latest DB price
  → BUY: current ≤ stop → STOP_HIT; current ≥ target → TARGET_HIT
  → SELL: current ≥ stop → STOP_HIT; current ≤ target → TARGET_HIT
  → age ≥ 30 days → EXPIRED
  → pnl_pct and pnl_dollars computed and stored

Paper Trading tab shows:
  Stats bar: total trades, open count, win rate, avg P&L %, total P&L $
  Open positions: entry, stop, target, shares — with manual Close button
  History: exit reason color-coded (TARGET_HIT=green, STOP_HIT=red, EXPIRED=gray)
```

### Path 6 — Signal Card Explainability

```
signal_engine._build_explanation(signal, component_scores, timing):
  Reads component scores, translates into natural language:
    price_magnitude → "large move / moderate move / small expected move"
    model_agreement → "strong agreement / moderate consensus / mixed signals"
    sentiment → "positive / negative / neutral sentiment"
    technical → "strong technicals / mixed technicals"
    fundamental → "solid fundamentals / mixed fundamentals"
  Assembles signal-specific sentence:
    BUY:  "BUY: {agree} on upside with {move}. {sent}, {tech}, {fund}. {macro}."
    SELL: "SELL: {agree} on downside with {move}. ..."
    HOLD: "HOLD: Score below the 77-point threshold. ..."
    DNT:  timing string (already explains the DNT reason)

Rendered in UI as a blue-left-bordered callout under "Why This Signal"
```

### Path 7 — Market Overview Tab

```
Browser: clicks "Market Overview" tab
  → initMarketTab() (runs once per session via _marketLoaded flag)
    → GET /api/market/slots → 8 slot configs from DB
    → For each slot with ticker:
        GET /api/market/quote/{ticker}
          → yfinance 5-min intraday bars
          → render mini Chart.js line (green/red by day direction)
    → GET /api/market/sectors
        → 11 sector ETF day changes (yfinance 2d/1d)
        → render horizontal bar chart
    → GET /api/market/movers
        → Polygon /v2/snapshot/.../gainers|losers
        → render Top Gainers / Top Losers tables

User edits a slot:
  → click ✏ → modal → type ticker + optional name → Save
  → slot updated in _trackerSlots[]
  → re-render grid + reload quote for new ticker
  → "Save Layout" → PUT /api/market/slots → UPSERT market_tracker_slots
```

### Path 8 — Backtesting / Signal Outcome Scoring (OHLC Path)

```
Startup (every restart):
  backfill_signal_outcomes(db)
    → SELECT BUY/SELL signals WHERE no SignalOutcome exists (NOT EXISTS subquery)
    → For each: INSERT SignalOutcome(entry_price, target_price, stop_loss, target_date)
    → Idempotent — safe to call multiple times, creates only missing rows

  score_pending_outcomes(db)
    → SELECT signal_outcomes WHERE actual_price IS NULL AND target_date <= TODAY
    → For each: SELECT StockPrice WHERE date BETWEEN entry AND target_date
    → max_high = max(high), min_low = min(low), actual = last close
    → BUY:  hit_target = max_high >= target; hit_stop = min_low <= stop
    → SELL: hit_target = min_low <= target; hit_stop = max_high >= stop
    → return_pct = (actual_close - entry) / entry × 100
    → UPDATE SET actual_price, hit_target, hit_stop, return_pct, scored_at

  _daily_scoring_loop() [background async task]
    → Sleeps 24 hours, then calls score_pending_outcomes() again

Manual triggers:
  POST /api/backtest/backfill      → backfill + score
  POST /api/backtest/score-pending → score only
  POST /api/backtest/rescore-ohlc  → rescore ALL existing rows with OHLC path
                                     (idempotent, use to fix old close-only scored rows)
```

### Path 9 — E*TRADE OAuth Flow

```
Authorize: GET /api/etrade/authorize
  → etrade.start_auth() → rauth.get_request_token()
  ← {login_url}  → user opens in browser

Verify: POST /api/etrade/verify {verifier_code}
  → etrade.complete_auth() → exchange → access token → etrade_token.json

Portfolio: GET /api/etrade/portfolio
  → E*TRADE AccountList API (production) → PositionList API
  ← [{symbol, qty, price_paid, total_cost, last_price, market_value,
      total_gain_loss, gain_loss_pct, days_gain_pct, pct_of_portfolio}]
```

### Path 10 — Dashboard Summary Load

```
Browser: loads Watchlist Dashboard tab
  → GET /api/watchlist/summary
  → For each watchlist symbol:
      DB: SELECT signals ORDER BY generated_at DESC LIMIT 1
      DB: SELECT sentiment aggregate (7d)
      DB: SELECT stock_prices ORDER BY price_date DESC LIMIT 1
  ← [{symbol, company, last_close, signal, score/139, target,
       stop, risk_reward, timing, regime, sentiment_score, sentiment_label}]
  → Browser renders summary table (color-coded BUY/HOLD/SELL/DNT)
```

### Path 11 — Interval Calibration Feedback Loop

```
On every analysis run:
  predictor stores Prediction rows with lower_bound and upper_bound

On every backtester scoring run (startup / daily loop / manual trigger):
  For each scored SignalOutcome:
    interval_calibrator.record_coverage(db, prediction_id, actual_price)
      → checks if lower_bound ≤ actual ≤ upper_bound
      → sets Prediction.actual_in_bounds = True/False

On next analysis run for same model/stock/horizon:
  interval_calibrator.get_scale(db, model_type, horizon)
    → counts last 200 scored Predictions for this model+horizon
    → if < 50: return 1.0 (no adjustment)
    → actual_coverage = count(actual_in_bounds=True) / total
    → scale = 0.80 / actual_coverage   (TARGET_COVERAGE=80%)
    → clamped to [0.5, 3.0]
    → cached 6h in-process
  interval_calibrator.apply(lower, upper, predicted, scale)
    → lower_adj = predicted - (predicted - lower) × scale
    → upper_adj = predicted + (upper - predicted) × scale
    → Returns adjusted bounds (centre unchanged)

Visible to user:
  GET /api/backtest/calibration/scales
    → {model: {horizon: scale}} for all 8 models × 3 horizons
```

---

## Appendix — Scoring Breakdown (Signal Engine v5)

| Component | Max Pts | Key Signals |
|---|---|---|
| Price Magnitude | 35 | Predicted % move × direction. >8%=35, >5%=28, >3%=20, >1%=12, >0%=5 |
| Model Agreement | 15 | All models agree=15, 80%+=12, 67%+=9, >50%=6 |
| Sentiment | 20 | 19-source weighted avg (calibrated + freshness-decayed). llm_analysis=2.5, fmp_analyst=2.5, investing_analyst=2.5 |
| Technical | 25 | RSI zone(5) + MACD cross(5) + Price>SMA20(5) + Bollinger(5) + Volume(5) |
| Fundamental | 11 | EPS>0(2) + PE 0-50(1) + D/E<200%(2) + ROIC>15%(2) + FCF_yield>5%(2) + EV/EBITDA<12(2) |
| Macro (FRED) | 10 | Yield curve + credit spreads + unemployment + consumer sentiment |
| Insider (EDGAR) | 8 | Buy cluster(4) + dollar size(2) + net buy ratio(2) |
| Market Intel | 15 | Options flow(5) + analyst consensus(4) + earnings beat rate(3) + short%(3) |
| **TOTAL** | **139** | **≥77 = BUY or SELL direction · <77 = HOLD** |

**Do-Not-Trade States** (returned instead of BUY/HOLD/SELL):

| State | Trigger |
|---|---|
| INSUFFICIENT_DATA | Fewer than 60 price rows |
| STALE_DATA | Last price >5 trading days old |
| EARNINGS_RISK | Earnings report within 3 days |
| TOO_VOLATILE | ATR/price ratio >8% (position sizing truly breaks down; 5-8% = soft warning instead) |
| LOW_MODEL_AGREEMENT | Fewer than 3 models produced valid predictions |
| CONFLICTING_SIGNALS | Score within ±5 of 77 AND models split 50/50 |

**Confidence (four dimensions, each 0.0–1.0):**

| Dimension | How computed |
|---|---|
| `model_confidence` | avg R² of successful models × dominant-direction fraction |
| `data_confidence` | `DataQualityReport.quality_score` |
| `signal_confidence` | `total_score / 139` |
| `trade_setup_confidence` | R/R ≥ 3.0 → 1.0; ≥ 2.0 → 0.85; ≥ 1.0 → 0.65; else → 0.35 |

Label derived from the four values: **High** = avg ≥ 0.74 AND min ≥ 0.50; **Medium** = avg ≥ 0.55; **Low** = else.
Earnings within 4-7 days or ATR/price 5-8% caps at Medium.

**Why four dimensions instead of score thresholds:** A signal can score 110/139 but have poor data quality or a bad R/R setup. Decomposing confidence into orthogonal dimensions means the label reflects all of those axes, not just the single aggregate score.

**Model Weighting Formula (v6 — regime-aware):**
```
weight(model) ∝ (1 / mean_MAE) × wf_direction_accuracy² × regime_multiplier
regime_multiplier = 1.5  if any recent run for this model was trained in current regime
                  = 1.0  otherwise
```
Walk-forward direction accuracy defaults to 0.5 (neutral) until WF has run for a model.
Fast models (linear, xgboost, lightgbm) get WF results stored after each analysis run (max once per 7 days).
Deep models (LSTM, Transformer, CNN-LSTM) get WF results after the weekend manual trigger.

**Direction Classifier Output (per horizon, supplementary to regression predictions):**

| Field | Notes |
|---|---|
| `up_prob` | Calibrated probability of UP move (Platt-scaled) |
| `down_prob` | Calibrated probability of DOWN move |
| `flat_prob` | Calibrated probability of FLAT (within noise band) |
| `direction` | Argmax: UP / DOWN / FLAT |
| `direction_confidence` | `1 - entropy/log(3)` — 0 = uncertain, 1 = certain |
| `is_calibrated` | True if CalibratedClassifierCV succeeded; False if fell back to raw XGB |

**Meta-Model Output (supplementary to signal, after ≥30 scored outcomes):**

| Field | Notes |
|---|---|
| `predicted_return_pct` | LightGBM-predicted 5-day return given current component scores and regime |
| `meta_direction` | "UP" if predicted_return_pct > 0, else "DOWN" |

**Signal Response Fields (full set from `generate_and_store()`):**

| Field | Type | Notes |
|---|---|---|
| `signal` | str | BUY / SELL / HOLD / DNT_STATE |
| `score` | float | 0–139, one decimal |
| `market_regime` | str | bull / bear / volatile / sideways / rate_shock |
| `current_price` | float | Latest close from DB |
| `entry_low` / `entry_high` | float | ±0.25 ATR around current (±0.5 ATR for HOLD) |
| `target_price` | float | Ensemble weighted price prediction |
| `stop_loss` | float | ±2.0 ATR from current (null for HOLD) |
| `risk_reward` | float | R/R ratio (null for HOLD / DNT) |
| `confidence` | str | High / Medium / Low (derived from four dimensions) |
| `model_confidence` | float | 0.0–1.0 |
| `data_confidence` | float | 0.0–1.0 |
| `signal_confidence` | float | 0.0–1.0 |
| `trade_setup_confidence` | float | 0.0–1.0 |
| `data_quality_score` | float | From DataQualityReport |
| `data_quality_flags` | list | List of quality issues (e.g., "gap_detected") |
| `timing` | str | Act Now / Wait for Pullback / Watch for Confirmation / Monitor / Caution — Earnings in N days |
| `earnings_warning` | bool | True if earnings 4-7 days away (soft warning) |
| `high_volatility_warning` | bool | True if ATR/price 5-8% (soft warning) |
| `atr_ratio` | float | ATR/price as a percentage |
| `next_earnings_date` | str | ISO date string or null |
| `target_date` | str | Signal date + 5 calendar days (for backtesting horizon) |
| `pct_change` | float | (ensemble_price - current) / current × 100 |
| `component_scores` | dict | 8 keys: price_magnitude, model_agreement, sentiment, technical, fundamental, macro, insider, market_intel |
| `explanation` | str | Plain-English reason string (computed, not stored in DB) |

**Paper Trade Default Parameters:**
- Position size: $1,000 per trade
- Stop loss / target: inherited from signal (ATR-based levels)
- Expiry: 30 days (EXPIRED exit reason)
- Exit reasons: STOP_HIT · TARGET_HIT · EXPIRED · SIGNAL_REVERSED · MANUAL

**Sentiment Freshness Decay:**
```
effective_weight = source_weight × exp(-age_days / 3.0)
```
τ = 3 days → 1-day-old article = 72% weight · 6-day-old = 13% weight

**Sentiment Source Weights (defaults, learned after 30 scored outcomes):**
`llm_analysis=2.5, fmp_analyst=2.5, investing_analyst=2.5, investing_earnings=2.0, edgar_8k=2.0,`
`investing_insider=1.8, fmp_social=1.6, investing_transcripts=1.5, stocktwits=1.5,`
`reddit/wallstreetbets=1.4, reddit/options=1.3, alphavantage=1.3, investing_company=1.3,`
`reddit/stocks=1.2, reddit/investing=1.2, reddit/StockMarket=1.2, marketwatch=1.2, fmp_news=1.2,`
`fear_greed=1.1, google_trends=1.0, newsapi=1.0, yfinance_news=1.0`

**Horizon-Specific Feature Exclusions:**
```
horizon ≤ 1d:  exclude macro + insider + fundamental + market_intel  (price/tech only)
horizon ≤ 5d:  exclude macro + insider                               (FRED/EDGAR too slow)
horizon ≤ 21d: exclude macro only                                    (insider data relevant at 21d)
horizon = 126d: no exclusions                                         (all features included)
VIX + sector performance: always included (short-term relevant regardless of horizon)
```
