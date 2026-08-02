import yfinance as yf
from datetime import date
from sqlalchemy.orm import Session
from sqlalchemy.dialects.postgresql import insert

from app.models.fundamental import Fundamental


def _safe_float(val) -> float | None:
    try:
        f = float(val) if val is not None else None
        if f is None or f != f or f == float("inf") or f == float("-inf"):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _safe_int(val) -> int | None:
    try:
        return int(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def fetch_and_store(db: Session, stock_id: int, symbol: str) -> dict:
    ticker = yf.Ticker(symbol)
    info = ticker.info or {}

    next_earnings = None
    try:
        cal = ticker.calendar
        if cal is not None and not cal.empty:
            raw = cal.get("Earnings Date")
            if raw is not None and len(raw) > 0:
                next_earnings = raw.iloc[0].date() if hasattr(raw.iloc[0], "date") else None
    except Exception:
        pass

    raw_data: dict = {
        k: str(v) for k, v in info.items()
        if k in {"sector", "industry", "longName", "country", "currency",
                 "beta", "52WeekChange", "shortRatio", "recommendationKey"}
    }

    # Augment with FMP key metrics TTM (ROIC, FCF yield, EV/EBITDA, etc.)
    try:
        from app.services import fmp as _fmp
        ttm = _fmp.get_key_metrics_ttm(symbol)
        if ttm:
            for fmp_key in ("roicTTM", "fcfYieldTTM", "peRatioTTM", "evToEbitdaTTM",
                            "debtToEquityTTM", "currentRatioTTM", "dividendYieldTTM",
                            "priceToBookRatioTTM"):
                val = ttm.get(fmp_key)
                if val is not None:
                    raw_data[fmp_key] = str(val)
    except Exception:
        pass

    data = {
        "pe_ratio": _safe_float(info.get("trailingPE")),
        "forward_pe": _safe_float(info.get("forwardPE")),
        "eps": _safe_float(info.get("trailingEps")),
        "eps_growth": _safe_float(info.get("earningsGrowth")),
        "revenue_growth": _safe_float(info.get("revenueGrowth")),
        "profit_margin": _safe_float(info.get("profitMargins")),
        "debt_to_equity": _safe_float(info.get("debtToEquity")),
        "market_cap": _safe_int(info.get("marketCap")),
        "dividend_yield": _safe_float(info.get("dividendYield")),
        "next_earnings_date": next_earnings,
        "raw_data": raw_data,
    }

    stmt = (
        insert(Fundamental)
        .values(stock_id=stock_id, **data)
        .on_conflict_do_update(
            index_elements=["stock_id"],
            set_={**data, "fetched_at": yf.utils.auto_adjust.__globals__.get("datetime", __import__("datetime").datetime).utcnow()}
        )
    )
    # Simpler upsert without datetime import gymnastics
    existing = db.query(Fundamental).filter(Fundamental.stock_id == stock_id).first()
    if existing:
        for k, v in data.items():
            setattr(existing, k, v)
    else:
        db.add(Fundamental(stock_id=stock_id, **data))
    db.commit()
    return data


def get(db: Session, stock_id: int) -> Fundamental | None:
    return db.query(Fundamental).filter(Fundamental.stock_id == stock_id).first()
