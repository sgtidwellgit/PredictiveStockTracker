"""
Market Intelligence service — four prediction-quality sub-signals sourced
entirely from yfinance (no extra API keys required).

  Unusual Options Activity   0–5 pts   volume > 3× open interest across chain
  Analyst Consensus          0–4 pts   mean target price upside vs current
  Earnings Surprise History  0–3 pts   beat/miss rate over last 4 quarters
  Short Interest             0–3 pts   short float % context

Combined max: 15 pts. Results cached 4 hours per ticker.
"""

from __future__ import annotations

from datetime import datetime

import yfinance as yf

_cache: dict[str, tuple[datetime, dict]] = {}
_TTL = 4 * 3_600


def get_market_intel(ticker: str) -> dict:
    """
    Returns dict with keys: options, analyst, earnings, short_interest.
    All sub-dicts contain raw values used by _score_market_intel() in the signal engine.
    """
    entry = _cache.get(ticker)
    if entry:
        ts, data = entry
        if (datetime.utcnow() - ts).total_seconds() < _TTL:
            return data

    result = {
        "options":        _get_options_flow(ticker),
        "analyst":        _get_analyst_data(ticker),
        "earnings":       _get_earnings_surprise(ticker),
        "short_interest": _get_short_interest(ticker),
    }
    _cache[ticker] = (datetime.utcnow(), result)
    return result


# ── Sub-signal fetchers ───────────────────────────────────────────────────────

def _get_options_flow(ticker: str) -> dict:
    """Identify unusual options activity: strikes where volume > 3× open interest."""
    try:
        t    = yf.Ticker(ticker)
        exps = t.options or []
        if not exps:
            return {}

        call_unusual = put_unusual = 0
        for exp in exps[:3]:          # nearest 3 expirations
            chain = t.option_chain(exp)

            cv  = chain.calls["volume"].fillna(0)
            coi = chain.calls["openInterest"].fillna(1).replace(0, 1)
            call_unusual += int(((cv > coi * 3) & (cv > 100)).sum())

            pv  = chain.puts["volume"].fillna(0)
            poi = chain.puts["openInterest"].fillna(1).replace(0, 1)
            put_unusual += int(((pv > poi * 3) & (pv > 100)).sum())

        direction = (
            1  if call_unusual > put_unusual else
            -1 if put_unusual  > call_unusual else
            0
        )
        return {
            "unusual":            (call_unusual + put_unusual) > 0,
            "direction":          direction,
            "call_unusual_count": call_unusual,
            "put_unusual_count":  put_unusual,
        }
    except Exception:
        return {}


def _get_analyst_data(ticker: str) -> dict:
    """Pull analyst mean target price and recommendation from yfinance."""
    try:
        info    = yf.Ticker(ticker).info
        target  = info.get("targetMeanPrice")
        current = info.get("currentPrice") or info.get("regularMarketPrice")
        rec     = info.get("recommendationMean")   # 1 = strong buy … 5 = strong sell
        num     = int(info.get("numberOfAnalystOpinions") or 0)

        upside = None
        if target and current and float(current) > 0:
            upside = round((float(target) - float(current)) / float(current), 4)

        return {
            "target_mean":         float(target) if target else None,
            "upside_pct":          upside,
            "recommendation_mean": float(rec)    if rec    else None,
            "num_analysts":        num,
        }
    except Exception:
        return {}


def _get_earnings_surprise(ticker: str) -> dict:
    """Last 4 quarters of earnings surprise % from yfinance earnings_history."""
    try:
        hist = yf.Ticker(ticker).earnings_history
        if hist is None or hist.empty:
            return {}
        surprises = hist["surprisePercent"].dropna().head(4)
        if surprises.empty:
            return {}
        return {
            "avg_surprise_pct": round(float(surprises.mean()), 4),
            "beat_count":       int((surprises > 0).sum()),
            "total_quarters":   int(len(surprises)),
        }
    except Exception:
        return {}


def _get_short_interest(ticker: str) -> dict:
    """Short interest as % of float and days-to-cover from yfinance."""
    try:
        info  = yf.Ticker(ticker).info
        pct   = info.get("shortPercentOfFloat")
        ratio = info.get("shortRatio")
        return {
            "short_pct_float": round(float(pct),   4) if pct   is not None else None,
            "short_ratio":     round(float(ratio), 2) if ratio is not None else None,
        }
    except Exception:
        return {}
