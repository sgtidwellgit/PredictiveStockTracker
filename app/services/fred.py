"""
FRED API v2 client — fetches macroeconomic indicator data from the
Federal Reserve Bank of St. Louis.

Endpoint: https://api.stlouisfed.org/fred/series/observations
Auth: api_key query parameter
Missing values in FRED are represented as "." and are dropped.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import requests

from app.config import settings

_FRED_URL = "https://api.stlouisfed.org/fred/series/observations"

# Daily series — align naturally with stock price dates
DAILY_SERIES: dict[str, str] = {
    "t10y2y":  "T10Y2Y",   # 10Y minus 2Y Treasury yield (yield curve)
    "dgs10":   "DGS10",    # 10-Year Treasury constant maturity rate
    "dgs2":    "DGS2",     # 2-Year Treasury constant maturity rate
    "baa10y":  "BAA10Y",   # Moody's BAA spread over 10Y (credit risk)
}

# Monthly series — forward-filled to daily when merged into price DataFrames
MONTHLY_SERIES: dict[str, str] = {
    "fedfunds":           "FEDFUNDS",  # Federal Funds effective rate
    "cpi":                "CPIAUCSL",  # CPI all urban consumers (SA)
    "unrate":             "UNRATE",    # Unemployment rate
    "consumer_sentiment": "UMCSENT",   # U-Mich consumer sentiment
}

# ── Module-level caches ───────────────────────────────────────────────────────

_snapshot_cache: dict | None = None
_snapshot_ts: datetime | None = None
_SNAPSHOT_TTL_SEC = 4 * 3600   # 4 hours

_df_cache: dict[tuple, pd.DataFrame] = {}
_DF_MAX_ENTRIES = 20            # evict oldest when full


# ── Internal helpers ──────────────────────────────────────────────────────────

def _fetch_series(series_id: str, start: date, end: date) -> pd.Series:
    """Fetch one FRED series as a date-indexed float Series. Returns empty on any failure."""
    if not settings.fred_api_key:
        return pd.Series(dtype=float)
    params = {
        "series_id":        series_id,
        "api_key":          settings.fred_api_key,
        "file_type":        "json",
        "observation_start": str(start),
        "observation_end":   str(end),
        "sort_order":       "asc",
    }
    try:
        resp = requests.get(_FRED_URL, params=params, timeout=10)
        resp.raise_for_status()
        records: dict[date, float] = {}
        for obs in resp.json().get("observations", []):
            if obs["value"] != ".":
                records[pd.to_datetime(obs["date"]).date()] = float(obs["value"])
        return pd.Series(records, dtype=float)
    except Exception:
        return pd.Series(dtype=float)


# ── Public API ────────────────────────────────────────────────────────────────

def get_fred_dataframe(start: date, end: date) -> pd.DataFrame:
    """
    Returns a date-indexed DataFrame with all FRED macro columns, forward-filled
    to every business day in [start, end].

    Columns: t10y2y, dgs10, dgs2, baa10y, fedfunds, cpi, unrate, consumer_sentiment
    Any column that fails to fetch is omitted; callers must check column existence.
    """
    key = (start, end)
    if key in _df_cache:
        return _df_cache[key]

    biz_days = pd.bdate_range(start=str(start), end=str(end))
    result = pd.DataFrame(index=biz_days)

    # Daily series
    for col, series_id in DAILY_SERIES.items():
        s = _fetch_series(series_id, start, end)
        if not s.empty:
            s.index = pd.DatetimeIndex([pd.Timestamp(d) for d in s.index])
            result[col] = s.reindex(result.index).ffill()

    # Monthly series — fetch extra lookback so the first daily row gets a value
    monthly_start = start - timedelta(days=65)
    for col, series_id in MONTHLY_SERIES.items():
        s = _fetch_series(series_id, monthly_start, end)
        if not s.empty:
            s.index = pd.DatetimeIndex([pd.Timestamp(d) for d in s.index])
            result[col] = s.reindex(result.index).ffill()

    # Convert DatetimeIndex → date for compatibility with price DataFrames
    result.index = result.index.date

    if len(_df_cache) >= _DF_MAX_ENTRIES:
        oldest = next(iter(_df_cache))
        del _df_cache[oldest]
    _df_cache[key] = result
    return result


def get_macro_snapshot() -> dict:
    """
    Returns the most recent value of each macro indicator as a flat dict.
    Used by the signal engine for scoring. Results are cached for 4 hours.
    """
    global _snapshot_cache, _snapshot_ts
    now = datetime.utcnow()
    if _snapshot_cache is not None and _snapshot_ts is not None:
        if (now - _snapshot_ts).total_seconds() < _SNAPSHOT_TTL_SEC:
            return _snapshot_cache

    today = date.today()
    df = get_fred_dataframe(today - timedelta(days=30), today)

    if df.empty:
        _snapshot_cache = {}
        _snapshot_ts = now
        return {}

    # Last non-NaN row per column
    snapshot: dict = {}
    for col in df.columns:
        series = df[col].dropna()
        if not series.empty:
            snapshot[col] = float(series.iloc[-1])

    _snapshot_cache = snapshot
    _snapshot_ts = now
    return snapshot
