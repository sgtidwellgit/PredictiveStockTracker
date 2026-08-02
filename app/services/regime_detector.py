"""
Rule-based market regime detection.

Regime priority order (first match wins):
  high_volatility  VIX > 25
  rate_shock       Yield curve deeply inverted + VIX elevated
  bear_trend       SPY 50d < 200d and 30d return < -3%
  bull_trend       SPY 50d > 200d and 30d return > +3%
  earnings_week    Next earnings within 5 days
  low_volatility   VIX < 15
  sideways         Catch-all
"""
from __future__ import annotations
import logging
import time
from datetime import date

import yfinance as yf

logger = logging.getLogger(__name__)

_REGIME_CACHE: dict = {}
_TTL = 3600 * 4  # 4 hours — regimes don't change intraday


def detect_regime(
    macro: dict | None = None,
    next_earnings_date=None,
) -> str:
    now = time.time()
    if "regime" in _REGIME_CACHE and now - _REGIME_CACHE.get("ts", 0) < _TTL:
        base = _REGIME_CACHE["regime"]
    else:
        base = _compute_regime(macro)
        _REGIME_CACHE["regime"] = base
        _REGIME_CACHE["ts"] = now

    if _is_earnings_week(next_earnings_date):
        return "earnings_week"
    return base


# ── Internal helpers ──────────────────────────────────────────────────────────

def _is_earnings_week(next_earnings_date) -> bool:
    if next_earnings_date is None:
        return False
    try:
        if isinstance(next_earnings_date, str):
            next_earnings_date = date.fromisoformat(next_earnings_date)
        days = (next_earnings_date - date.today()).days
        return 0 <= days <= 5
    except Exception:
        return False


def _compute_regime(macro: dict | None) -> str:
    vix = _fetch_vix()

    if vix is not None:
        if vix > 25:
            return "high_volatility"
        low_vol = vix < 15
    else:
        low_vol = False

    # Yield-curve inversion + elevated fear → rate shock
    if macro:
        t10y2y = macro.get("t10y2y")
        if t10y2y is not None and t10y2y < -0.5 and (vix is None or vix > 18):
            return "rate_shock"

    # SPY trend
    spy_regime = _fetch_spy_regime()
    if spy_regime in ("bear_trend", "bull_trend"):
        return spy_regime

    if low_vol:
        return "low_volatility"
    return "sideways"


def _fetch_vix() -> float | None:
    try:
        data = yf.download("^VIX", period="5d", interval="1d", progress=False, auto_adjust=True)
        if data.empty:
            return None
        close = data["Close"]
        return float(close.iloc[-1])
    except Exception:
        return None


def _fetch_spy_regime() -> str | None:
    try:
        spy = yf.download("SPY", period="1y", interval="1d", progress=False, auto_adjust=True)
        if spy.empty or len(spy) < 50:
            return None
        close = spy["Close"]
        sma50  = float(close.rolling(50).mean().iloc[-1])
        sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else sma50
        ret30  = float((close.iloc[-1] - close.iloc[-22]) / close.iloc[-22])
        if sma50 < sma200 and ret30 < -0.03:
            return "bear_trend"
        if sma50 > sma200 and ret30 > 0.03:
            return "bull_trend"
        return None
    except Exception:
        return None
