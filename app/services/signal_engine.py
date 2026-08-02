"""
Signal Engine — aggregates ML predictions, sentiment, technicals, fundamentals,
macro, insider activity, and market intelligence into a BUY / HOLD / SELL signal
(or a do-not-trade state) with entry/target/stop levels.

Scoring (0–139):
  Predicted price magnitude & direction  0–35
  Model agreement                        0–15
  Sentiment                              0–20
  Technical confluence                   0–25
  Fundamental health                     0–11  (5 base + 6 FMP: ROIC, FCF yield, EV/EBITDA)
  Macro environment (FRED)               0–10
  Insider transactions (EDGAR)           0–8
  Market intelligence                    0–15

Do-not-trade states (returned instead of BUY/HOLD/SELL when data is untrustworthy):
  INSUFFICIENT_DATA   — fewer than 60 price rows
  STALE_DATA          — last price > 5 trading days old
  EARNINGS_RISK       — earnings within 3 days (hard stop, not just a warning)
  TOO_VOLATILE        — ATR/price ratio > 6% (position sizing impossible)
  LOW_MODEL_AGREEMENT — fewer than 3 models produced valid predictions
  CONFLICTING_SIGNALS — score within ±5 of the 77-pt threshold AND models split 50/50

Four confidence dimensions (0.0–1.0):
  model_confidence       R²-weighted agreement across models
  data_confidence        DataQualityReport.quality_score
  signal_confidence      total_score / 139
  trade_setup_confidence R/R quality (stop and target relative to ATR)
"""

from __future__ import annotations
from datetime import date, timedelta
from sqlalchemy.orm import Session

from app.models.stock import Stock
from app.models.signal import Signal
from app.models.indicator import TechnicalIndicator
from app.models.price import StockPrice
from app.services.fundamentals import get as get_fundamentals
from app.services.fred import get_macro_snapshot
from app.services.edgar import get_insider_summary
from app.services.market_intel import get_market_intel
from app.services.data_quality import DataQualityReport
from app.services import regime_detector
from app.services import component_calibrator


# ── Helpers ───────────────────────────────────────────────────────────────────

def _f(val) -> float:
    try:
        return float(val) if val is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _latest_indicator(db: Session, stock_id: int) -> TechnicalIndicator | None:
    return (
        db.query(TechnicalIndicator)
        .filter(TechnicalIndicator.stock_id == stock_id)
        .order_by(TechnicalIndicator.indicator_date.desc())
        .first()
    )


def _latest_price(db: Session, stock_id: int) -> StockPrice | None:
    return (
        db.query(StockPrice)
        .filter(StockPrice.stock_id == stock_id, StockPrice.source == "yfinance")
        .order_by(StockPrice.price_date.desc())
        .first()
    )


# ── Do-not-trade gate ─────────────────────────────────────────────────────────

def _do_not_trade_state(
    short_preds: dict,
    current: float,
    ind: TechnicalIndicator | None,
    quality: DataQualityReport | None,
    fund,
    total_score: float,
    direction: int,
) -> str | None:
    """Return a do-not-trade state string, or None to proceed normally."""

    # Data gates (highest priority — these supersede scoring)
    if quality is not None:
        reason = quality.do_not_trade_reason()
        if reason:
            return reason

    # Earnings within 3 days = hard stop (7 days triggers only a warning)
    if fund and fund.next_earnings_date:
        days_to = (fund.next_earnings_date - date.today()).days
        if 0 <= days_to <= 3:
            return "EARNINGS_RISK"

    # Fewer than 3 models produced a valid prediction
    valid_preds = [r for r in short_preds.values() if "predicted_price" in r and "error" not in r]
    if len(valid_preds) < 3:
        return "LOW_MODEL_AGREEMENT"

    # Extreme volatility — hard block above 8% ATR/price (position sizing truly breaks down)
    # 5-8% triggers a soft warning but is still tradeable (handled after scoring below)
    if ind is not None and current > 0:
        atr = _f(ind.atr_14)
        if atr / current > 0.08:
            return "TOO_VOLATILE"

    # Conflicting signals: score near threshold (72–82) AND models split 50/50
    if 72 <= total_score <= 82:
        votes = sum(
            1 for r in valid_preds
            if r["predicted_price"] > current
        )
        total_votes = len(valid_preds)
        if total_votes >= 4 and abs(votes - total_votes / 2) <= 1:
            return "CONFLICTING_SIGNALS"

    return None


# ── Component scorers ─────────────────────────────────────────────────────────

def _score_price_magnitude(pct_change: float, direction: int) -> float:
    move = pct_change * direction
    if move > 8:   return 35
    if move > 5:   return 28
    if move > 3:   return 20
    if move > 1:   return 12
    if move > 0:   return 5
    return 0


def _score_model_agreement(short_preds: dict, direction: int, current_price: float) -> float:
    votes = 0
    total = 0
    for result in short_preds.values():
        if "predicted_price" in result and "error" not in result:
            total += 1
            if result["predicted_price"] > current_price:
                model_dir = 1
            elif result["predicted_price"] < current_price:
                model_dir = -1
            else:
                continue
            if model_dir == direction:
                votes += 1
    if total == 0:
        return 0
    ratio = votes / total
    if ratio == 1.0:   return 15
    if ratio >= 0.80:  return 12
    if ratio >= 0.67:  return 9
    if ratio > 0.50:   return 6
    return 0


def _score_sentiment(sentiment: dict, direction: int) -> float:
    if not sentiment:
        return 10
    raw_score   = _f(sentiment.get("score", 0))
    count       = int(sentiment.get("count", 0))
    count_weight = min(1.0, count / 50)
    aligned     = raw_score * direction
    base        = ((aligned + 1) / 2) * 20
    return round(base * (0.6 + 0.4 * count_weight), 2)


def _score_technicals(ind: TechnicalIndicator | None, current: float, direction: int) -> float:
    if ind is None:
        return 12
    score = 0.0
    rsi      = _f(ind.rsi_14)
    macd     = _f(ind.macd)
    macd_sig = _f(ind.macd_signal)
    sma20    = _f(ind.sma_20)
    bb_upper = _f(ind.bb_upper)
    bb_lower = _f(ind.bb_lower)

    if direction > 0:
        score += 5 if 30 <= rsi <= 60 else (2 if rsi < 30 else 0)
    else:
        score += 5 if 40 <= rsi <= 70 else (2 if rsi > 70 else 0)

    if direction > 0 and macd > macd_sig:    score += 5
    elif direction < 0 and macd < macd_sig:  score += 5

    if sma20 > 0:
        if direction > 0 and current > sma20:    score += 5
        elif direction < 0 and current < sma20:  score += 5

    band_range = bb_upper - bb_lower
    if band_range > 0:
        position = (current - bb_lower) / band_range
        if direction > 0 and position < 0.5:    score += 5
        elif direction < 0 and position > 0.5:  score += 5

    score += 5  # volume confirmation (reserved; gives benefit of the doubt)
    return score


def _score_fundamentals(fund, direction: int) -> float:
    if fund is None:
        return 2.5
    score = 0.0
    if _f(fund.eps) > 0:                      score += 2
    pe = _f(fund.pe_ratio)
    if pe == 0 or 0 < pe < 50:                score += 1
    if _f(fund.debt_to_equity) < 200:         score += 2

    # FMP key metrics TTM stored in raw_data
    raw = fund.raw_data or {}
    try:
        roic = float(raw.get("roicTTM") or 0)
        if roic > 0.15:   score += 2   # >15% ROIC — strong capital efficiency
        elif roic > 0.08: score += 1
    except (TypeError, ValueError):
        pass
    try:
        fcf_yield = float(raw.get("fcfYieldTTM") or 0)
        if fcf_yield > 0.05:   score += 2   # >5% FCF yield — healthy cash generation
        elif fcf_yield > 0.02: score += 1
    except (TypeError, ValueError):
        pass
    try:
        ev_ebitda = float(raw.get("evToEbitdaTTM") or 0)
        if 0 < ev_ebitda < 12:  score += 2   # reasonable valuation
        elif 0 < ev_ebitda < 20: score += 1
    except (TypeError, ValueError):
        pass

    return score


def _score_macro(macro: dict, direction: int) -> float:
    if not macro:
        return 5.0
    raw        = 0.0
    components = 0

    t10y2y = macro.get("t10y2y")
    if t10y2y is not None:
        components += 1
        if t10y2y > 0.5:    raw += 3
        elif t10y2y > 0:    raw += 2
        elif t10y2y > -0.5: raw += 1

    baa10y = macro.get("baa10y")
    if baa10y is not None:
        components += 1
        if baa10y < 1.5:    raw += 3
        elif baa10y < 2.5:  raw += 2
        elif baa10y < 3.5:  raw += 1

    unrate = macro.get("unrate")
    if unrate is not None:
        components += 1
        if unrate < 4.0:    raw += 2
        elif unrate < 5.0:  raw += 1

    umcsent = macro.get("consumer_sentiment")
    if umcsent is not None:
        components += 1
        if umcsent > 85:    raw += 2
        elif umcsent > 70:  raw += 1

    if components == 0:
        return 5.0
    max_raw = components * (10 / 4)
    scaled  = (raw / max_raw) * 10 if max_raw > 0 else 5.0
    return round(10 - scaled if direction < 0 else scaled, 2)


def _score_insider(insider: dict, direction: int) -> float:
    if not insider:
        return 4.0
    buy_count  = insider.get("buy_count", 0)
    sell_count = insider.get("sell_count", 0)
    buy_value  = insider.get("buy_value", 0.0)
    raw = 0.0
    if buy_count >= 3:   raw += 4.0
    elif buy_count >= 1: raw += 2.0
    if buy_value >= 1_000_000:  raw += 2.0
    elif buy_value >= 100_000:  raw += 1.0
    if sell_count > 0 and buy_count == 0:   raw = max(0.0, raw - 3.0)
    elif sell_count > buy_count * 2:        raw = max(0.0, raw - 1.0)
    raw = min(8.0, raw)
    return round(8.0 - raw if direction < 0 else raw, 2)


def _score_market_intel(intel: dict, direction: int) -> float:
    if not intel:
        return 7.5
    raw = 0.0

    opts    = intel.get("options", {})
    unusual = opts.get("unusual", False) if opts else False
    opt_dir = opts.get("direction", 0) if opts else 0
    if unusual:
        raw += 5.0 if opt_dir == direction else (2.5 if opt_dir == 0 else 0.5)
    else:
        raw += 2.5

    analyst = intel.get("analyst", {})
    upside  = analyst.get("upside_pct") if analyst else None
    num     = (analyst.get("num_analysts") or 0) if analyst else 0
    if analyst and upside is not None and num >= 3:
        if direction > 0:
            raw += 4.0 if upside > 0.20 else (3.0 if upside > 0.10 else (2.0 if upside > 0 else 0))
        else:
            raw += 4.0 if upside < 0 else (2.5 if upside < 0.05 else 0.5)
    else:
        raw += 2.0

    earn  = intel.get("earnings", {})
    total = (earn.get("total_quarters") or 0) if earn else 0
    if earn and total >= 2:
        beat   = earn.get("beat_count", 0)
        misses = total - beat
        if direction > 0:
            raw += 3.0 if beat >= 3 else (2.0 if beat >= 2 else (1.0 if beat >= 1 else 0))
        else:
            raw += 3.0 if misses >= 3 else (2.0 if misses >= 2 else (1.0 if misses >= 1 else 0))
    else:
        raw += 1.5

    si     = intel.get("short_interest", {})
    si_pct = float(si.get("short_pct_float") or 0.0) if si else 0.0
    if si and si.get("short_pct_float") is not None:
        if direction > 0:
            raw += 3.0 if si_pct < 0.05 else (2.0 if si_pct < 0.10 else 1.5)
        else:
            raw += 3.0 if si_pct < 0.05 else (2.0 if si_pct < 0.10 else 1.0)
    else:
        raw += 1.5

    return round(min(15.0, raw), 2)


# ── Weighted ensemble ─────────────────────────────────────────────────────────

def _ensemble_price(
    short_preds: dict,
    model_weights: dict[str, float] | None = None,
) -> tuple[float, float]:
    """Weighted average of model predictions. Returns (price, 0.0)."""
    weighted_sum  = 0.0
    weight_total  = 0.0

    for model_name, result in short_preds.items():
        if "error" in result or "predicted_price" not in result:
            continue
        # Combine R² quality with learned historical MAPE weight
        r2_w = max(0.01, _f((result.get("metrics") or {}).get("r2", 0.5)))
        perf_w = (model_weights or {}).get(model_name, 1.0)
        w = r2_w * perf_w
        weighted_sum  += result["predicted_price"] * w
        weight_total  += w

    if weight_total == 0:
        return 0.0, 0.0
    return weighted_sum / weight_total, 0.0


# ── Four confidence dimensions ────────────────────────────────────────────────

def _compute_confidence_dims(
    short_preds: dict,
    current: float,
    total_score: float,
    rr: float | None,
    quality: DataQualityReport | None,
) -> dict:
    """Compute the four 0.0–1.0 confidence dimensions."""

    # 1. Model confidence: avg R² of successful models, penalised by disagreement
    r2_vals = []
    directions = []
    for result in short_preds.values():
        if "error" in result or "predicted_price" not in result:
            continue
        r2 = _f((result.get("metrics") or {}).get("r2", 0.5))
        r2_vals.append(max(0.0, min(1.0, r2)))
        directions.append(1 if result["predicted_price"] >= current else -1)

    if r2_vals:
        avg_r2 = sum(r2_vals) / len(r2_vals)
        dominant = max(directions.count(1), directions.count(-1)) / len(directions) if directions else 0.5
        model_conf = round(avg_r2 * dominant, 4)
    else:
        model_conf = 0.0

    # 2. Data confidence: directly from quality report
    data_conf = round(quality.quality_score, 4) if quality else 0.5

    # 3. Signal confidence: normalised score
    signal_conf = round(min(1.0, total_score / 139.0), 4)

    # 4. Trade setup confidence: R/R quality + ATR validity
    if rr is None:
        trade_conf = 0.30
    elif rr >= 3.0:
        trade_conf = 1.0
    elif rr >= 2.0:
        trade_conf = 0.85
    elif rr >= 1.0:
        trade_conf = 0.65
    else:
        trade_conf = 0.35

    return {
        "model_confidence":       model_conf,
        "data_confidence":        data_conf,
        "signal_confidence":      signal_conf,
        "trade_setup_confidence": trade_conf,
    }


def _roll_up_confidence(dims: dict) -> str:
    """Derive the legacy High / Medium / Low label from the four dimensions."""
    vals = list(dims.values())
    avg  = sum(vals) / len(vals) if vals else 0
    mn   = min(vals) if vals else 0
    if avg >= 0.74 and mn >= 0.50:
        return "High"
    if avg >= 0.55:
        return "Medium"
    return "Low"


# ── Main entry point ──────────────────────────────────────────────────────────

def generate_and_store(
    db: Session,
    stock: Stock,
    predictions_result: dict,
    sentiment: dict,
    quality: DataQualityReport | None = None,
    model_weights: dict[str, float] | None = None,
) -> dict:
    ind              = _latest_indicator(db, stock.id)
    latest_price_row = _latest_price(db, stock.id)
    fund             = get_fundamentals(db, stock.id)

    if latest_price_row is None:
        return {"error": "No price data available"}

    current     = _f(latest_price_row.close)
    short_preds = predictions_result.get("predictions", {}).get("short", {})

    ensemble_price, _ = _ensemble_price(short_preds, model_weights)
    if ensemble_price == 0:
        ensemble_price = current

    pct_change = (ensemble_price - current) / current * 100 if current else 0
    direction  = 1 if pct_change >= 0 else -1

    try:
        macro = get_macro_snapshot()
    except Exception:
        macro = {}

    try:
        insider = get_insider_summary(stock.symbol)
    except Exception:
        insider = {}

    try:
        intel = get_market_intel(stock.symbol)
    except Exception:
        intel = {}

    p_score = _score_price_magnitude(pct_change, direction)
    a_score = _score_model_agreement(short_preds, direction, current)
    s_score = _score_sentiment(sentiment, direction)
    t_score = _score_technicals(ind, current, direction)
    f_score = _score_fundamentals(fund, direction)
    m_score = _score_macro(macro, direction)
    i_score = _score_insider(insider, direction)
    k_score = _score_market_intel(intel, direction)

    # Apply learned calibration multipliers (all 1.0 until 30+ outcomes exist)
    cw = component_calibrator.get_weights(db)
    total = (
        p_score * cw["price_magnitude"] +
        a_score * cw["model_agreement"] +
        s_score * cw["sentiment"] +
        t_score * cw["technical"] +
        f_score * cw["fundamental"] +
        m_score * cw["macro"] +
        i_score * cw["insider"] +
        k_score * cw["market_intel"]
    )

    # ATR sizing
    atr = _f(ind.atr_14) if ind else current * 0.02

    # ── Do-not-trade gate ────────────────────────────────────────────────────
    dnt = _do_not_trade_state(short_preds, current, ind, quality, fund, total, direction)
    if dnt:
        signal_data = _build_dnt_response(dnt, stock, current, fund, quality, total, p_score, a_score, s_score, t_score, f_score, m_score, i_score, k_score)
        _persist_signal(db, stock, signal_data, ind, fund)
        return signal_data

    # ── Normal BUY / HOLD / SELL ─────────────────────────────────────────────
    if total >= 77 and direction > 0:
        signal = "BUY"
    elif total >= 77 and direction < 0:
        signal = "SELL"
    else:
        signal = "HOLD"

    if signal == "BUY":
        entry_low  = round(current - 0.25 * atr, 2)
        entry_high = round(current + 0.25 * atr, 2)
        stop_loss  = round(current - 2.0 * atr, 2)
        target     = round(ensemble_price, 2)
        rr = round((target - current) / (current - stop_loss), 2) if current != stop_loss else None
    elif signal == "SELL":
        entry_low  = round(current - 0.25 * atr, 2)
        entry_high = round(current + 0.25 * atr, 2)
        stop_loss  = round(current + 2.0 * atr, 2)
        target     = round(ensemble_price, 2)
        rr = round((current - target) / (stop_loss - current), 2) if stop_loss != current else None
    else:
        entry_low  = round(current - 0.5 * atr, 2)
        entry_high = round(current + 0.5 * atr, 2)
        stop_loss  = None
        target     = round(ensemble_price, 2)
        rr         = None

    # Four confidence dimensions
    conf_dims   = _compute_confidence_dims(short_preds, current, total, rr, quality)
    confidence  = _roll_up_confidence(conf_dims)

    # Timing
    rsi       = _f(ind.rsi_14) if ind else 50
    macd_hist = _f(ind.macd_hist) if ind else 0
    if signal == "BUY":
        if rsi > 62:            timing = "Wait for Pullback"
        elif abs(macd_hist) < 0.05 * current * 0.001: timing = "Watch for Confirmation"
        else:                   timing = "Act Now"
    elif signal == "SELL":
        if rsi < 38:            timing = "Wait for Bounce"
        elif abs(macd_hist) < 0.05 * current * 0.001: timing = "Watch for Confirmation"
        else:                   timing = "Act Now"
    else:
        timing = "Monitor"

    # Earnings check (soft — 4-7 days = warning, 0-3 days = hard stop above)
    earnings_warning = False
    next_earnings    = None
    if fund and fund.next_earnings_date:
        next_earnings      = fund.next_earnings_date
        days_to_earnings   = (next_earnings - date.today()).days
        if 4 <= days_to_earnings <= 7:
            earnings_warning = True
            timing           = f"Caution — Earnings in {days_to_earnings} days"
            if confidence == "High":
                confidence = "Medium"

    # High-volatility warning (5-8% ATR/price — tradeable but wider stops required)
    high_volatility_warning = False
    atr_ratio = (atr / current) if current > 0 else 0.0
    if 0.05 < atr_ratio <= 0.08:
        high_volatility_warning = True
        if confidence == "High":
            confidence = "Medium"

    # Regime
    try:
        regime = regime_detector.detect_regime(macro, next_earnings)
    except Exception:
        regime = "unknown"

    target_date = date.today() + timedelta(days=5)

    signal_data = {
        "signal":                 signal,
        "score":                  round(total, 1),
        "market_regime":          regime,
        "current_price":          round(current, 2),
        "entry_low":              entry_low,
        "entry_high":             entry_high,
        "target_price":           target,
        "stop_loss":              stop_loss,
        "risk_reward":            rr,
        "confidence":             confidence,
        **conf_dims,
        "data_quality_score":     quality.quality_score if quality else None,
        "data_quality_flags":     quality.flags if quality else [],
        "timing":                    timing,
        "earnings_warning":          earnings_warning,
        "high_volatility_warning":   high_volatility_warning,
        "atr_ratio":                 round(atr_ratio * 100, 2),   # as a percentage
        "next_earnings_date":        str(next_earnings) if next_earnings else None,
        "target_date":            str(target_date),
        "pct_change":             round(pct_change, 2),
        "component_scores": {
            "price_magnitude": p_score,
            "model_agreement": a_score,
            "sentiment":       round(s_score, 1),
            "technical":       t_score,
            "fundamental":     f_score,
            "macro":           m_score,
            "insider":         i_score,
            "market_intel":    k_score,
        },
        "component_weights": cw,
    }

    signal_data["explanation"] = _build_explanation(signal, signal_data["component_scores"], timing)

    _persist_signal(db, stock, signal_data, ind, fund)
    return signal_data


# ── Persistence helpers ───────────────────────────────────────────────────────

def _build_explanation(signal: str, scores: dict, timing: str) -> str:
    """Plain-English reason for every signal — readable in the UI, storable for audit."""
    p = scores.get("price_magnitude", 0)
    a = scores.get("model_agreement", 0)
    s = scores.get("sentiment", 0)
    t = scores.get("technical", 0)
    f = scores.get("fundamental", 0)
    m = scores.get("macro", 0)

    # Price move
    if p >= 28:   move = "a large predicted price move"
    elif p >= 20: move = "a moderate predicted price move"
    elif p >= 12: move = "a small predicted price move"
    else:         move = "minimal predicted price movement"

    # Model agreement
    if a >= 12:   agree = "models strongly agree"
    elif a >= 9:  agree = "models broadly agree"
    elif a >= 6:  agree = "models partially agree"
    else:         agree = "models are divided"

    # Sentiment
    if s >= 15:   sent = "sentiment is strongly supportive"
    elif s >= 10: sent = "sentiment is supportive"
    elif s >= 5:  sent = "sentiment is mildly supportive"
    else:         sent = "sentiment is weak"

    # Technicals
    if t >= 20:   tech = "technicals are very strong"
    elif t >= 15: tech = "technicals support the move"
    elif t >= 10: tech = "technicals are mixed"
    else:         tech = "technicals are weak"

    # Fundamentals
    if f >= 8:    fund = "fundamentals are strong"
    elif f >= 5:  fund = "fundamentals are solid"
    elif f >= 3:  fund = "fundamentals are adequate"
    else:         fund = "fundamentals are weak"

    # Macro
    if m >= 7:    macro = "macro environment is favorable"
    elif m >= 4:  macro = "macro conditions are neutral"
    else:         macro = "macro headwinds are present"

    if signal == "BUY":
        return (f"BUY: {agree} on upside with {move}. "
                f"{sent.capitalize()}, {tech}, and {fund}. {macro.capitalize()}.")
    elif signal == "SELL":
        return (f"SELL: {agree} on downside with {move}. "
                f"{sent.capitalize()}, {tech}, and {fund}. {macro.capitalize()}.")
    elif signal == "HOLD":
        return (f"HOLD: Score below the 77-point threshold. {agree.capitalize()}, "
                f"{tech}, and {sent}. Awaiting a clearer directional setup.")
    else:
        return timing  # DNT — timing message already explains it


def _build_dnt_response(
    state: str,
    stock: Stock,
    current: float,
    fund,
    quality: DataQualityReport | None,
    total: float,
    p_score: float, a_score: float, s_score: float,
    t_score: float, f_score: float, m_score: float,
    i_score: float, k_score: float,
) -> dict:
    next_earnings = fund.next_earnings_date if fund and fund.next_earnings_date else None
    return {
        "signal":             state,
        "score":              round(total, 1),
        "market_regime":      None,
        "current_price":      round(current, 2),
        "entry_low":          None,
        "entry_high":         None,
        "target_price":       None,
        "stop_loss":          None,
        "risk_reward":        None,
        "confidence":         "Low",
        "model_confidence":   None,
        "data_confidence":    quality.quality_score if quality else None,
        "signal_confidence":  None,
        "trade_setup_confidence": None,
        "data_quality_score": quality.quality_score if quality else None,
        "data_quality_flags": quality.flags if quality else [],
        "timing":             _dnt_timing(state),
        "explanation":        _dnt_timing(state),
        "earnings_warning":   state == "EARNINGS_RISK",
        "next_earnings_date": str(next_earnings) if next_earnings else None,
        "target_date":        None,
        "pct_change":         0.0,
        "component_scores": {
            "price_magnitude": p_score,
            "model_agreement": a_score,
            "sentiment":       round(s_score, 1),
            "technical":       t_score,
            "fundamental":     f_score,
            "macro":           m_score,
            "insider":         i_score,
            "market_intel":    k_score,
        },
    }


def _dnt_timing(state: str) -> str:
    return {
        "INSUFFICIENT_DATA":   "Need more price history before trading",
        "STALE_DATA":          "Price data is stale — refresh before trading",
        "EARNINGS_RISK":       "Do not trade — earnings in ≤ 3 days",
        "TOO_VOLATILE":        "ATR too wide — position sizing undefined",
        "LOW_MODEL_AGREEMENT": "Models disagree — wait for consensus",
        "CONFLICTING_SIGNALS": "Score and models conflict — stand aside",
    }.get(state, "Do not trade")


def _persist_signal(
    db: Session,
    stock: Stock,
    signal_data: dict,
    ind: TechnicalIndicator | None,
    fund,
) -> Signal:
    target_date_str   = signal_data.get("target_date")
    next_earn_str     = signal_data.get("next_earnings_date")
    target_date_val   = date.fromisoformat(target_date_str) if target_date_str else None
    next_earn_val     = date.fromisoformat(next_earn_str) if next_earn_str else None

    _skip = {
        "target_date", "next_earnings_date", "pct_change",
        "component_scores", "market_regime",
        "model_confidence", "data_confidence", "signal_confidence", "trade_setup_confidence",
        "data_quality_score", "data_quality_flags",
    }

    existing = (
        db.query(Signal)
        .filter(Signal.stock_id == stock.id, Signal.horizon == "short")
        .first()
    )

    if existing:
        for k, v in signal_data.items():
            if k not in _skip and hasattr(existing, k):
                setattr(existing, k, v)
        existing.market_regime          = signal_data.get("market_regime")
        existing.model_confidence       = signal_data.get("model_confidence")
        existing.data_confidence        = signal_data.get("data_confidence")
        existing.signal_confidence      = signal_data.get("signal_confidence")
        existing.trade_setup_confidence = signal_data.get("trade_setup_confidence")
        existing.data_quality_score     = signal_data.get("data_quality_score")
        existing.data_quality_flags     = signal_data.get("data_quality_flags")
        existing.component_scores       = signal_data.get("component_scores")
        existing.target_date            = target_date_val
        existing.next_earnings_date     = next_earn_val
        signal_row = existing
    else:
        signal_row = Signal(
            stock_id                = stock.id,
            horizon                 = "short",
            signal                  = signal_data["signal"],
            score                   = signal_data.get("score"),
            market_regime           = signal_data.get("market_regime"),
            current_price           = signal_data.get("current_price"),
            entry_low               = signal_data.get("entry_low"),
            entry_high              = signal_data.get("entry_high"),
            target_price            = signal_data.get("target_price"),
            stop_loss               = signal_data.get("stop_loss"),
            risk_reward             = signal_data.get("risk_reward"),
            confidence              = signal_data.get("confidence", "Low"),
            model_confidence        = signal_data.get("model_confidence"),
            data_confidence         = signal_data.get("data_confidence"),
            signal_confidence       = signal_data.get("signal_confidence"),
            trade_setup_confidence  = signal_data.get("trade_setup_confidence"),
            data_quality_score      = signal_data.get("data_quality_score"),
            data_quality_flags      = signal_data.get("data_quality_flags"),
            timing                  = signal_data.get("timing", "Monitor"),
            component_scores        = signal_data.get("component_scores"),
            earnings_warning        = signal_data.get("earnings_warning", False),
            next_earnings_date      = next_earn_val,
            target_date             = target_date_val,
        )
        db.add(signal_row)

    db.flush()

    # Expose the DB row id back to signal_data so paper trading can link to it
    signal_data["signal_db_id"] = signal_row.id

    # Record backtest outcome for actionable signals
    try:
        from app.services import backtester
        backtester.record_signal_outcome(db, signal_row, signal_data, symbol=stock.symbol)
    except Exception:
        pass

    db.commit()

    # ── Paper trade auto-management ──────────────────────────────────────────
    # Open a paper trade on BUY/SELL; skip if one is already open in that
    # direction; close any opposite-direction trade with SIGNAL_REVERSED.
    try:
        from datetime import datetime, timezone
        from app.models.paper_trade import PaperTrade as _PT
        from app.services import paper_trading as _pt

        new_sig = signal_data.get("signal")
        if new_sig in ("BUY", "SELL"):
            opposite = "SELL" if new_sig == "BUY" else "BUY"

            # Close opposite-direction open trade (signal reversed)
            open_opposite = (
                db.query(_PT)
                .filter(_PT.stock_id == stock.id, _PT.is_open == True, _PT.direction == opposite)
                .first()
            )
            if open_opposite:
                latest_px = _latest_price(db, stock.id)
                exit_px   = float(latest_px.close) if latest_px else float(open_opposite.entry_price)
                _pt._close_trade(db, open_opposite, exit_px, "SIGNAL_REVERSED",
                                 datetime.now(tz=timezone.utc))

            # Open new trade only if not already holding one in this direction
            already_open = (
                db.query(_PT)
                .filter(_PT.stock_id == stock.id, _PT.is_open == True, _PT.direction == new_sig)
                .first()
            )
            if not already_open:
                _pt.open_trade(db, signal_data, stock.id)
    except Exception as _e:
        logger.debug("Paper trade hook failed for %s: %s", stock.symbol, _e)

    return signal_row
