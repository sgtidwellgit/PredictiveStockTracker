"""
Market Overview service.
Provides intraday quotes (yfinance), top movers (Polygon), and sector performance.
All results are cached to avoid hammering APIs on repeated tab opens.
"""
from __future__ import annotations
import logging
import time

import requests
import yfinance as yf
from sqlalchemy.orm import Session

from app.config import settings

logger = logging.getLogger(__name__)

_CACHE: dict = {}
_TTL_QUOTE   = 300   # 5 min  — intraday prices
_TTL_MOVERS  = 600   # 10 min — gainers/losers
_TTL_SECTORS = 300   # 5 min  — sector ETFs

DEFAULT_SLOTS: list[dict] = [
    {"slot_position": 0, "ticker": "^DJI",  "display_name": "DOW"},
    {"slot_position": 1, "ticker": "^IXIC", "display_name": "NASDAQ"},
    {"slot_position": 2, "ticker": "^GSPC", "display_name": "S&P 500"},
    {"slot_position": 3, "ticker": "^RUT",  "display_name": "RUSSELL 2000"},
    {"slot_position": 4, "ticker": None,    "display_name": None},
    {"slot_position": 5, "ticker": None,    "display_name": None},
    {"slot_position": 6, "ticker": None,    "display_name": None},
    {"slot_position": 7, "ticker": None,    "display_name": None},
]

SECTOR_ETFS = [
    ("XLK",  "Technology"),
    ("XLV",  "Healthcare"),
    ("XLF",  "Financials"),
    ("XLE",  "Energy"),
    ("XLY",  "Cons. Cyclical"),
    ("XLP",  "Cons. Defensive"),
    ("XLI",  "Industrials"),
    ("XLB",  "Materials"),
    ("XLRE", "Real Estate"),
    ("XLU",  "Utilities"),
    ("XLC",  "Comm. Svcs"),
]


# ── Slot management ───────────────────────────────────────────────────────────

def get_slots(db: Session) -> list[dict]:
    from app.models.market_tracker import MarketTrackerSlot
    rows = {r.slot_position: r for r in db.query(MarketTrackerSlot).all()}
    result = []
    for d in DEFAULT_SLOTS:
        pos = d["slot_position"]
        if pos in rows:
            r = rows[pos]
            result.append({"slot_position": pos, "ticker": r.ticker, "display_name": r.display_name})
        else:
            result.append(dict(d))
    return result


def save_slots(db: Session, slots: list[dict]) -> None:
    from app.models.market_tracker import MarketTrackerSlot
    for s in slots:
        pos     = int(s["slot_position"])
        ticker  = (s.get("ticker") or "").strip().upper() or None
        display = (s.get("display_name") or "").strip() or None
        row = db.query(MarketTrackerSlot).filter(MarketTrackerSlot.slot_position == pos).first()
        if row:
            row.ticker       = ticker
            row.display_name = display
        else:
            db.add(MarketTrackerSlot(slot_position=pos, ticker=ticker, display_name=display))
    db.commit()


# ── Intraday quote ────────────────────────────────────────────────────────────

def get_intraday(ticker: str) -> dict:
    key    = f"intraday:{ticker}"
    cached = _CACHE.get(key, {})
    if time.time() - cached.get("ts", 0) < _TTL_QUOTE:
        return cached["data"]

    try:
        t    = yf.Ticker(ticker)
        hist = t.history(period="1d", interval="5m")

        # Weekend / pre-market: fall back to last available trading day
        if hist.empty:
            hist = t.history(period="5d", interval="5m")
            if not hist.empty:
                last_day = hist.index[-1].date()
                hist = hist[hist.index.map(lambda x: x.date()) == last_day]

        if hist.empty:
            return {}

        open_price = float(hist["Open"].iloc[0])
        current    = float(hist["Close"].iloc[-1])
        day_high   = float(hist["High"].max())
        day_low    = float(hist["Low"].min())
        day_vol    = int(hist["Volume"].sum())
        day_change     = round(current - open_price, 4)
        day_change_pct = round((day_change / open_price) * 100, 3) if open_price else 0.0

        points = [
            {"time": idx.strftime("%H:%M"), "price": round(float(row["Close"]), 4)}
            for idx, row in hist.iterrows()
        ]

        data = {
            "ticker":        ticker,
            "current_price": round(current, 2),
            "open_price":    round(open_price, 2),
            "day_high":      round(day_high, 2),
            "day_low":       round(day_low, 2),
            "day_volume":    day_vol,
            "day_change":    round(day_change, 4),
            "day_change_pct": round(day_change_pct, 3),
            "intraday":      points,
        }
        _CACHE[key] = {"data": data, "ts": time.time()}
        return data

    except Exception as e:
        logger.warning("Intraday fetch failed for %s: %s", ticker, e)
        return {}


# ── Top movers ────────────────────────────────────────────────────────────────

def get_top_movers(limit: int = 10) -> dict:
    key    = "movers"
    cached = _CACHE.get(key, {})
    if time.time() - cached.get("ts", 0) < _TTL_MOVERS:
        return cached["data"]

    gainers, losers = [], []
    poly_key = getattr(settings, "polygon_api_key", "")

    if poly_key:
        gainers, losers = _movers_polygon(poly_key, limit)

    # Fall back to Yahoo Finance screener when Polygon isn't configured or returns empty
    if not gainers and not losers:
        gainers, losers = _movers_yahoo(limit)

    data = {"gainers": gainers, "losers": losers}
    _CACHE[key] = {"data": data, "ts": time.time()}
    return data


def _movers_polygon(poly_key: str, limit: int) -> tuple[list, list]:
    base    = "https://api.polygon.io/v2/snapshot/locale/us/markets/stocks"
    headers = {"Authorization": f"Bearer {poly_key}"}
    gainers, losers = [], []
    try:
        r = requests.get(f"{base}/gainers", headers=headers, timeout=10)
        if r.status_code == 200:
            for t in (r.json().get("tickers") or [])[:limit]:
                d = t.get("day", {})
                gainers.append({
                    "ticker":     t.get("ticker", ""),
                    "price":      round(float(d.get("c") or 0), 2),
                    "change_pct": round(float(t.get("todaysChangePerc") or 0), 2),
                    "volume":     int(d.get("v") or 0),
                })
        else:
            logger.warning("Polygon gainers returned %s", r.status_code)
    except Exception as e:
        logger.warning("Polygon gainers failed: %s", e)
    try:
        r = requests.get(f"{base}/losers", headers=headers, timeout=10)
        if r.status_code == 200:
            for t in (r.json().get("tickers") or [])[:limit]:
                d = t.get("day", {})
                losers.append({
                    "ticker":     t.get("ticker", ""),
                    "price":      round(float(d.get("c") or 0), 2),
                    "change_pct": round(float(t.get("todaysChangePerc") or 0), 2),
                    "volume":     int(d.get("v") or 0),
                })
        else:
            logger.warning("Polygon losers returned %s", r.status_code)
    except Exception as e:
        logger.warning("Polygon losers failed: %s", e)
    return gainers, losers


def _movers_yahoo(limit: int) -> tuple[list, list]:
    """Use Yahoo Finance predefined screeners — free, no API key required."""
    _YF_HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept":     "application/json",
    }
    base = "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved"
    gainers, losers = [], []

    for scr_id, target in (("day_gainers", gainers), ("day_losers", losers)):
        try:
            r = requests.get(
                base,
                params={"scrIds": scr_id, "count": limit},
                headers=_YF_HEADERS,
                timeout=10,
            )
            if r.status_code != 200:
                logger.warning("Yahoo screener %s returned %s", scr_id, r.status_code)
                continue
            quotes = (
                (r.json().get("finance") or {})
                .get("result") or [{}]
            )[0].get("quotes") or []
            for q in quotes[:limit]:
                price = q.get("regularMarketPrice") or 0
                chg   = q.get("regularMarketChangePercent") or 0
                vol   = q.get("regularMarketVolume") or 0
                sym   = q.get("symbol", "")
                if not sym:
                    continue
                target.append({
                    "ticker":     sym,
                    "price":      round(float(price), 2),
                    "change_pct": round(float(chg), 2),
                    "volume":     int(vol),
                })
        except Exception as e:
            logger.warning("Yahoo screener %s failed: %s", scr_id, e)

    return gainers, losers


# ── Sector performance (yfinance sector ETFs) ─────────────────────────────────

def get_sector_performance() -> list[dict]:
    key    = "sectors"
    cached = _CACHE.get(key, {})
    if time.time() - cached.get("ts", 0) < _TTL_SECTORS:
        return cached["data"]

    result = []
    for sym, name in SECTOR_ETFS:
        try:
            hist = yf.Ticker(sym).history(period="2d", interval="1d")
            if len(hist) >= 2:
                prev = float(hist["Close"].iloc[-2])
                curr = float(hist["Close"].iloc[-1])
                chg  = round((curr - prev) / prev * 100, 3) if prev else 0.0
            elif len(hist) == 1:
                curr = float(hist["Close"].iloc[-1])
                chg  = 0.0
            else:
                continue
            result.append({"symbol": sym, "name": name, "change_pct": chg, "price": round(curr, 2)})
        except Exception:
            pass

    _CACHE[key] = {"data": result, "ts": time.time()}
    return result


def invalidate_cache() -> None:
    _CACHE.clear()
