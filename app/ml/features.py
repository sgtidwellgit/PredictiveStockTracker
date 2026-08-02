"""
Shared feature engineering for all ML models.
Sequence models (LSTM, Transformer, CNN-LSTM) use build_sequence_features.
Tabular models (XGBoost, LightGBM, Linear) use build_tabular_features.

horizon_days controls which enriched columns are included:
  1d  (nextday): price / volume / volatility / sector / VIX only
                 Macro, insider, fundamentals are too slow-moving to help 1-day prediction
  5d  (short):   above + market intel (options flow, analyst, short interest)
  21d (medium):  above + insider activity + earnings beat rate
  126d (long):   everything — macro/FRED, insider, all fundamentals matter over months
"""

import numpy as np
import pandas as pd

# Columns that are useful only at medium+ horizons
_MACRO_COLS = frozenset({
    "t10y2y", "dgs10", "baa10y", "fedfunds", "cpi", "unrate", "consumer_sentiment",
})
_INSIDER_COLS = frozenset({
    "insider_buy_count_60d", "insider_sell_count_60d",
    "insider_net_ratio_60d", "eightk_count_30d",
})
_FUNDAMENTAL_COLS = frozenset({
    "earnings_beat_rate", "earnings_avg_surprise",
})
_MARKET_INTEL_COLS = frozenset({
    "analyst_upside_pct", "analyst_recommendation", "analyst_count",
    "short_pct_float", "short_ratio",
    "options_unusual_flag", "options_unusual_direction",
})

_ALL_ENRICHED = _MACRO_COLS | _INSIDER_COLS | _FUNDAMENTAL_COLS | _MARKET_INTEL_COLS


def _excluded_for_horizon(horizon_days: int) -> frozenset:
    """Return the set of enriched columns to DROP for this horizon."""
    if horizon_days <= 1:
        return _MACRO_COLS | _INSIDER_COLS | _FUNDAMENTAL_COLS | _MARKET_INTEL_COLS
    if horizon_days <= 5:
        return _MACRO_COLS | _INSIDER_COLS
    if horizon_days <= 21:
        return _MACRO_COLS
    return frozenset()  # 126d — include everything


def build_sequence_features(df: pd.DataFrame, horizon_days: int = 0) -> np.ndarray:
    """2-D float32 array (time_steps × features) for sequence models."""
    excluded = _excluded_for_horizon(horizon_days) if horizon_days > 0 else frozenset()

    feats = pd.DataFrame(index=df.index)

    feats["close"]       = df["close"]
    feats["high"]        = df["high"]
    feats["low"]         = df["low"]
    feats["volume"]      = df["volume"]
    feats["returns_1d"]  = df["close"].pct_change(1)
    feats["returns_5d"]  = df["close"].pct_change(5)
    feats["vol_20d"]     = feats["returns_1d"].rolling(20).std()

    typical   = (df["high"] + df["low"] + df["close"]) / 3
    vwap_denom = df["volume"].rolling(20).sum().replace(0, np.nan)
    vwap      = (typical * df["volume"]).rolling(20).sum() / vwap_denom
    feats["price_vs_vwap"] = (df["close"] / vwap).replace([np.inf, -np.inf], np.nan)

    for col in _ALL_ENRICHED:
        if col in excluded:
            continue
        if col in df.columns:
            feats[col] = df[col]

    # VIX and sector are always useful even at short horizons
    for col in ("vix", "vix_change_5d", "stock_vs_sector"):
        if col in df.columns:
            feats[col] = df[col]

    return feats.dropna().values.astype(np.float32)


def build_tabular_features(df: pd.DataFrame, horizon_days: int = 0) -> pd.DataFrame:
    """Tabular feature DataFrame for tree / linear models."""
    excluded = _excluded_for_horizon(horizon_days) if horizon_days > 0 else frozenset()

    feat = pd.DataFrame(index=df.index)

    feat["close"]          = df["close"]
    feat["high"]           = df["high"]
    feat["low"]            = df["low"]
    feat["volume"]         = df["volume"]

    for lag in (1, 2, 3, 5, 10, 20):
        feat[f"close_lag_{lag}"]  = df["close"].shift(lag)
        feat[f"return_lag_{lag}"] = df["close"].pct_change(lag)

    feat["vol_5d"]          = df["close"].pct_change(1).rolling(5).std()
    feat["vol_20d"]         = df["close"].pct_change(1).rolling(20).std()
    feat["sma_10"]          = df["close"].rolling(10).mean()
    feat["sma_20"]          = df["close"].rolling(20).mean()
    feat["price_vs_sma20"]  = df["close"] / feat["sma_20"].replace(0, np.nan)
    feat["high_low_ratio"]  = df["high"] / df["low"].replace(0, np.nan)
    feat["day_of_week"]     = pd.to_datetime(df.index).dayofweek
    feat["month"]           = pd.to_datetime(df.index).month

    typical    = (df["high"] + df["low"] + df["close"]) / 3
    vwap_denom = df["volume"].rolling(20).sum().replace(0, np.nan)
    vwap       = (typical * df["volume"]).rolling(20).sum() / vwap_denom
    feat["price_vs_vwap"] = (df["close"] / vwap).replace([np.inf, -np.inf], np.nan)

    # VIX and sector are always useful
    for col in ("vix", "vix_change_5d", "stock_vs_sector"):
        if col in df.columns:
            feat[col] = df[col]

    for col in _ALL_ENRICHED:
        if col in excluded:
            continue
        if col in df.columns:
            feat[col] = df[col]

    return feat.dropna()
