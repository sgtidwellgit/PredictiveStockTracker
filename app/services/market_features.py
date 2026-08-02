"""
Market-level feature enrichment.
Fetches VIX and sector ETF data from yfinance and merges them into the price
DataFrame so all ML models get macro context as additional features.
Failures are silently swallowed — models check column existence before using.
"""

from datetime import timedelta
import numpy as np
import pandas as pd
import yfinance as yf

from app.config import settings


SECTOR_ETFS = {
    "Technology":             "XLK",
    "Healthcare":             "XLV",
    "Financial Services":     "XLF",
    "Energy":                 "XLE",
    "Consumer Cyclical":      "XLY",
    "Consumer Defensive":     "XLP",
    "Industrials":            "XLI",
    "Basic Materials":        "XLB",
    "Real Estate":            "XLRE",
    "Utilities":              "XLU",
    "Communication Services": "XLC",
}


def _fetch_close(ticker_sym: str, start, end) -> pd.Series:
    """Return daily close Series indexed by Python date, or empty Series on failure."""
    try:
        df = yf.Ticker(ticker_sym).history(
            start=str(start),
            end=str(end + timedelta(days=5)),
            auto_adjust=True,
        )
        if df.empty:
            return pd.Series(dtype=float)
        df.index = pd.to_datetime(df.index).date
        return df["Close"].rename(ticker_sym)
    except Exception:
        return pd.Series(dtype=float)


def enrich(df: pd.DataFrame, sector: str | None = None, ticker: str | None = None) -> pd.DataFrame:
    """
    Returns a copy of df extended with:
      vwap_20d, price_vs_vwap       — computed locally from OHLCV (always present)
      vix, vix_change_5d            — VIX index level and 5-day momentum
      sector_return_5d, stock_vs_sector — relative strength vs sector ETF
      t10y2y, dgs10, baa10y, ...    — FRED macroeconomic indicators (when key configured)
      insider_buy_count_60d, ...    — EDGAR insider transaction features (when ticker provided)

    New columns are NaN where data is unavailable.
    ML feature builders skip columns that are not present so everything degrades gracefully.
    """
    if df.empty:
        return df

    out = df.copy()

    # ── VWAP (local, no network) ──────────────────────────────────────────────
    typical    = (df["high"] + df["low"] + df["close"]) / 3
    vwap_denom = df["volume"].rolling(20).sum().replace(0, np.nan)
    vwap       = (typical * df["volume"]).rolling(20).sum() / vwap_denom
    out["vwap_20d"]      = vwap
    out["price_vs_vwap"] = (df["close"] / vwap).replace([np.inf, -np.inf], np.nan)

    start = df.index[0]
    end   = df.index[-1]

    # ── VIX ───────────────────────────────────────────────────────────────────
    vix = _fetch_close("^VIX", start, end)
    if not vix.empty:
        out["vix"]          = vix.reindex(out.index).ffill()
        out["vix_change_5d"] = out["vix"].pct_change(5)

    # ── Sector ETF relative strength ──────────────────────────────────────────
    etf_sym = SECTOR_ETFS.get(sector or "")
    if etf_sym:
        etf = _fetch_close(etf_sym, start, end)
        if not etf.empty:
            etf_ret5              = etf.pct_change(5)
            out["sector_return_5d"] = etf_ret5.reindex(out.index).ffill()
            stock_ret5            = df["close"].pct_change(5)
            out["stock_vs_sector"] = stock_ret5 - out["sector_return_5d"]

    # ── FRED macroeconomic enrichment ─────────────────────────────────────────
    if settings.fred_api_key:
        try:
            from app.services.fred import get_fred_dataframe
            fred_df = get_fred_dataframe(start, end)
            if not fred_df.empty:
                fred_idx = pd.DatetimeIndex([pd.Timestamp(d) for d in fred_df.index])
                for col in fred_df.columns:
                    s = pd.Series(fred_df[col].values, index=fred_idx)
                    out[col] = s.reindex(out.index).ffill()
        except Exception:
            pass

    # ── EDGAR insider / 8-K enrichment ────────────────────────────────────────
    # These are current-state scalars broadcast across all rows so the models
    # learn the correlation between insider activity and price trajectory.
    if ticker:
        try:
            from app.services.edgar import get_insider_summary, get_recent_8k_events
            insider = get_insider_summary(ticker, days=60)
            events  = get_recent_8k_events(ticker, days=30)
            out["insider_buy_count_60d"]  = float(insider.get("buy_count", 0))
            out["insider_sell_count_60d"] = float(insider.get("sell_count", 0))
            out["insider_net_ratio_60d"]  = float(insider.get("net_ratio", 0.0))
            out["eightk_count_30d"]       = float(len(events))
        except Exception:
            pass

    # ── Market intelligence enrichment ────────────────────────────────────────
    if ticker:
        try:
            from app.services.market_intel import get_market_intel
            intel = get_market_intel(ticker)

            analyst = intel.get("analyst", {})
            out["analyst_upside_pct"]       = float(analyst.get("upside_pct") or 0.0)
            out["analyst_recommendation"]   = float(analyst.get("recommendation_mean") or 3.0)
            out["analyst_count"]            = float(analyst.get("num_analysts") or 0.0)

            earn  = intel.get("earnings", {})
            total = earn.get("total_quarters", 0) or 0
            out["earnings_beat_rate"]    = float(earn.get("beat_count", 0)) / total if total > 0 else 0.5
            out["earnings_avg_surprise"] = float(earn.get("avg_surprise_pct") or 0.0)

            # FMP earnings history overrides yfinance when available (more reliable)
            try:
                from app.services import fmp as _fmp
                fmp_beat = _fmp.compute_beat_rate(ticker)
                if fmp_beat is not None:
                    out["earnings_beat_rate"] = fmp_beat
            except Exception:
                pass

            si = intel.get("short_interest", {})
            out["short_pct_float"] = float(si.get("short_pct_float") or 0.0)
            out["short_ratio"]     = float(si.get("short_ratio") or 0.0)

            opts = intel.get("options", {})
            out["options_unusual_flag"]      = 1.0 if opts.get("unusual") else 0.0
            out["options_unusual_direction"] = float(opts.get("direction") or 0.0)
        except Exception:
            pass

    return out
