from datetime import date, timedelta
from sqlalchemy.orm import Session
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.models.stock import Stock
from app.models.model_run import ModelRun
from app.models.prediction import Prediction
from app.models.daily_snapshot import DailySnapshot
from app.services.data_fetcher import get_price_dataframe, fetch_prices_yfinance
from app.services.sentiment import get_aggregate_sentiment
from app.services.market_features import enrich
from app.services import fundamentals as fund_service
from app.services import signal_engine
from app.services import data_quality as dq
from app.services import model_weighter
from app.services import interval_calibrator
from app.ml import (
    linear, lstm, xgboost_model, transformer, cnn_lstm, lightgbm_model,
    naive_last_close, naive_ma_20, direction_classifier,
)
from app.ml import meta_model

HORIZONS = {
    "nextday": 1,
    "short":   5,
    "medium":  21,
    "long":    126,
}

MODEL_MODULES = {
    "linear":           linear,
    "lstm":             lstm,
    "xgboost":          xgboost_model,
    "transformer":      transformer,
    "cnn_lstm":         cnn_lstm,
    "lightgbm":         lightgbm_model,
    "naive_last_close": naive_last_close,
    "naive_ma_20":      naive_ma_20,
}


def _safe_metric(val) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if f != f or f == float("inf") or f == float("-inf"):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _save_snapshot(db: Session, stock: Stock, results: dict, quality: dq.DataQualityReport | None) -> None:
    sig = results.get("signal", {})
    if not sig or "error" in sig:
        return

    sentiment = results.get("sentiment", {})
    cs        = sig.get("component_scores", {})

    model_preds: dict = {}
    for horizon, models in results.get("predictions", {}).items():
        model_preds[horizon] = {}
        for model_name, pred in models.items():
            if model_name == "_direction":
                if "error" not in pred:
                    model_preds[horizon]["_direction"] = {
                        k: float(v) if isinstance(v, (int, float)) else v
                        for k, v in pred.items()
                    }
                continue
            if "error" not in pred:
                m = pred.get("metrics") or {}
                model_preds[horizon][model_name] = {
                    "predicted_price": _safe_metric(pred.get("predicted_price")),
                    "lower_bound":     _safe_metric(pred.get("lower_bound")),
                    "upper_bound":     _safe_metric(pred.get("upper_bound")),
                    "confidence":      _safe_metric(pred.get("confidence")),
                    "target_date":     str(pred["target_date"]) if pred.get("target_date") else None,
                    "weight":          _safe_metric(pred.get("weight")),
                    "cal_scale":       _safe_metric(pred.get("cal_scale")),
                    "metrics": {
                        "mae":  _safe_metric(m.get("mae")),
                        "rmse": _safe_metric(m.get("rmse")),
                        "r2":   _safe_metric(m.get("r2")),
                        "mape": _safe_metric(m.get("mape")),
                    },
                }

    values = {
        "stock_id":               stock.id,
        "symbol":                 stock.symbol,
        "run_date":               date.today(),
        "signal":                 sig.get("signal"),
        "score":                  _safe_metric(sig.get("score")),
        "confidence":             sig.get("confidence"),
        "market_regime":          sig.get("market_regime"),
        "current_price":          _safe_metric(sig.get("current_price")),
        "target_price":           _safe_metric(sig.get("target_price")),
        "pct_change":             _safe_metric(sig.get("pct_change")),
        "stop_loss":              _safe_metric(sig.get("stop_loss")),
        "risk_reward":            _safe_metric(sig.get("risk_reward")),
        "data_quality_score":     _safe_metric(quality.quality_score) if quality else None,
        "model_confidence":       _safe_metric(sig.get("model_confidence")),
        "data_confidence":        _safe_metric(sig.get("data_confidence")),
        "signal_confidence":      _safe_metric(sig.get("signal_confidence")),
        "trade_setup_confidence": _safe_metric(sig.get("trade_setup_confidence")),
        "score_price_magnitude":  _safe_metric(cs.get("price_magnitude")),
        "score_model_agreement":  _safe_metric(cs.get("model_agreement")),
        "score_sentiment":        _safe_metric(cs.get("sentiment")),
        "score_technical":        _safe_metric(cs.get("technical")),
        "score_fundamental":      _safe_metric(cs.get("fundamental")),
        "score_macro":            _safe_metric(cs.get("macro")),
        "score_insider":          _safe_metric(cs.get("insider")),
        "score_market_intel":     _safe_metric(cs.get("market_intel")),
        "sentiment_score":        _safe_metric(sentiment.get("score")),
        "sentiment_label":        sentiment.get("label"),
        "sentiment_count":        sentiment.get("count"),
        "model_predictions":      model_preds,
    }

    stmt = pg_insert(DailySnapshot).values(**values)
    stmt = stmt.on_conflict_do_update(
        constraint="uq_snapshot_stock_date",
        set_={k: v for k, v in values.items() if k not in ("stock_id", "symbol", "run_date")},
    )
    try:
        db.execute(stmt)
        db.commit()
    except Exception:
        db.rollback()


def run_full_analysis(
    db: Session,
    symbol: str,
    models: list[str] | None = None,
    horizons: list[str] | None = None,
) -> dict:
    models   = models   or list(MODEL_MODULES.keys())
    horizons = horizons or list(HORIZONS.keys())

    stock = db.query(Stock).filter(Stock.symbol == symbol.upper()).first()
    if not stock:
        raise ValueError(f"Stock {symbol} not found. Fetch data first.")

    df = get_price_dataframe(db, stock.id, limit=750)
    if len(df) < 100:
        fetch_prices_yfinance(db, symbol, period="2y")
        df = get_price_dataframe(db, stock.id, limit=750)

    # Enrich — track whether it fully succeeded for the quality report
    enrichment_ok = True
    try:
        df = enrich(df, sector=stock.sector, ticker=symbol.upper())
    except Exception:
        enrichment_ok = False

    # Data quality assessment (before training — let the signal engine be honest)
    quality = dq.assess(df, enrichment_succeeded=enrichment_ok)

    # Refresh fundamentals
    try:
        fund_service.fetch_and_store(db, stock.id, symbol.upper())
    except Exception:
        pass

    try:
        sentiment = get_aggregate_sentiment(db, stock.id)
    except Exception:
        sentiment = {"score": 0.0, "count": 0, "label": "neutral", "by_source": {}}

    results = {
        "symbol":        symbol.upper(),
        "sentiment":     sentiment,
        "predictions":   {},
        "data_quality":  {
            "score": quality.quality_score,
            "flags": quality.flags,
            "price_rows": quality.price_row_count,
            "stale_days": quality.stale_days,
        },
    }

    # Detect current regime early so model weights can use it for boosting
    current_regime: str | None = None
    try:
        from app.services.regime_detector import detect_regime
        current_regime = detect_regime()
    except Exception:
        pass

    for horizon_name in horizons:
        horizon_days = HORIZONS[horizon_name]
        results["predictions"][horizon_name] = {}

        # Per-model performance weights for this horizon — regime-aware
        weights = model_weighter.get_weights(db, stock.id, horizon_name, current_regime)

        # Direction classifier (UP/DOWN/FLAT) for this horizon
        dir_result: dict | None = None
        try:
            direction_classifier.train(df, horizon_days, symbol.upper())
            dir_result = direction_classifier.predict(df, horizon_days, symbol.upper())
        except Exception:
            pass

        if dir_result:
            results["predictions"][horizon_name]["_direction"] = dir_result

        for model_name in models:
            module = MODEL_MODULES.get(model_name)
            if module is None:
                results["predictions"][horizon_name][model_name] = {"error": "Unknown model"}
                continue
            try:
                train_result = module.train(df, horizon_days, symbol.upper())
                pred_result  = module.predict(df, horizon_days, symbol.upper())

                # Apply empirical interval calibration
                cal_scale = interval_calibrator.get_scale(db, model_name, horizon_name)
                if cal_scale != 1.0:
                    pred_result["lower_bound"], pred_result["upper_bound"] = interval_calibrator.apply(
                        pred_result.get("lower_bound"),
                        pred_result.get("upper_bound"),
                        pred_result["predicted_price"],
                        cal_scale,
                    )

                db.query(ModelRun).filter(
                    ModelRun.stock_id   == stock.id,
                    ModelRun.model_type == model_name,
                    ModelRun.horizon    == horizon_name,
                    ModelRun.is_active  == True,
                ).update({"is_active": False})

                m = train_result["metrics"]
                model_run = ModelRun(
                    stock_id               = stock.id,
                    model_type             = model_name,
                    horizon                = horizon_name,
                    horizon_days           = horizon_days,
                    mae                    = _safe_metric(m.get("mae")),
                    rmse                   = _safe_metric(m.get("rmse")),
                    r2                     = _safe_metric(m.get("r2")),
                    mape                   = _safe_metric(m.get("mape")),
                    model_path             = train_result.get("model_path"),
                    hyperparameters        = train_result.get("top_features"),
                    market_regime          = current_regime,
                    feature_importance_json= train_result.get("feature_importance_json"),
                    tune_params            = train_result.get("tune_params"),
                    is_active              = True,
                )
                db.add(model_run)
                db.flush()

                db.add(Prediction(
                    model_run_id    = model_run.id,
                    stock_id        = stock.id,
                    target_date     = date.today() + timedelta(days=horizon_days),
                    predicted_price = pred_result["predicted_price"],
                    lower_bound     = pred_result.get("lower_bound"),
                    upper_bound     = pred_result.get("upper_bound"),
                    confidence      = pred_result.get("confidence"),
                ))

                results["predictions"][horizon_name][model_name] = {
                    **pred_result,
                    "metrics":       {k: _safe_metric(v) for k, v in m.items()},
                    "target_date":   str(date.today() + timedelta(days=horizon_days)),
                    "weight":        round(weights.get(model_name, 0.0) * 100, 1),
                    "cal_scale":     cal_scale,
                }

            except Exception as e:
                results["predictions"][horizon_name][model_name] = {"error": str(e)}

    db.commit()

    # ── Walk-forward validation (out-of-sample, no look-ahead bias) ──────────
    # Runs fast models only; skips any model that already has a recent WF result
    # (within 7 days) to avoid re-running the expensive sliding window every time.
    _run_walk_forward_update(db, stock.id, df)

    try:
        weights_short = model_weighter.get_weights(db, stock.id, "short", current_regime)
        signal = signal_engine.generate_and_store(
            db, stock, results, sentiment,
            quality=quality,
            model_weights=weights_short,
        )
        results["signal"] = signal
        results["model_weights"] = model_weighter.weights_to_display(weights_short, current_regime)
    except Exception as e:
        results["signal"] = {"error": str(e)}

    # Meta-model: predicts expected return from component scores (available after signal)
    try:
        cs = (results.get("signal") or {}).get("component_scores") or {}
        meta_pred = meta_model.predict_meta(
            component_scores    = cs,
            market_regime       = current_regime,
            sentiment_score     = sentiment.get("score"),
            data_quality_score  = quality.quality_score if quality else None,
            signal              = (results.get("signal") or {}).get("signal", "BUY"),
        )
        if meta_pred:
            results["meta_model"] = meta_pred
    except Exception:
        pass

    _save_snapshot(db, stock, results, quality)
    return results


_WF_MODELS    = ("linear", "xgboost", "lightgbm")  # fast models only for WF
_WF_FRESH_DAYS = 7                                  # skip re-run if result < N days old


def _run_walk_forward_update(db: Session, stock_id: int, df) -> None:
    """
    Run walk-forward validation for fast models on the short (5-day) horizon,
    storing wf_direction_accuracy / wf_mape / wf_n_windows on the latest ModelRun row.
    Skips models whose last active run already has a fresh WF result.
    """
    from datetime import datetime, timezone, timedelta
    from app.services import walk_forward as wf

    cutoff = datetime.now(tz=timezone.utc) - timedelta(days=_WF_FRESH_DAYS)

    for model_name in _WF_MODELS:
        try:
            run = (
                db.query(ModelRun)
                .filter(
                    ModelRun.stock_id   == stock_id,
                    ModelRun.model_type == model_name,
                    ModelRun.horizon    == "short",
                    ModelRun.is_active  == True,
                )
                .order_by(ModelRun.trained_at.desc())
                .first()
            )
            if run is None:
                continue

            # Skip if already has a fresh WF result
            trained_at = run.trained_at
            if trained_at.tzinfo is None:
                trained_at = trained_at.replace(tzinfo=timezone.utc)
            if run.wf_direction_accuracy is not None and trained_at >= cutoff:
                continue

            module = MODEL_MODULES.get(model_name)
            if module is None:
                continue

            wf_result = wf.validate(df, module, horizon_days=5, symbol=str(stock_id))
            if wf_result.get("n_windows", 0) == 0:
                continue

            run.wf_direction_accuracy = wf_result["direction_accuracy"]
            run.wf_mape               = wf_result["mape"]
            run.wf_n_windows          = wf_result["n_windows"]

        except Exception as _e:
            import logging as _log
            _log.getLogger(__name__).debug("WF update failed for %s/%s: %s", model_name, stock_id, _e)

    try:
        db.commit()
    except Exception:
        db.rollback()
