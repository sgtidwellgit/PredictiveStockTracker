import yfinance as yf
import pandas as pd
import requests
from datetime import datetime, date
from sqlalchemy.orm import Session
from sqlalchemy.dialects.postgresql import insert

from app.models.stock import Stock
from app.models.price import StockPrice
from app.config import settings


def get_or_create_stock(db: Session, symbol: str) -> Stock:
    stock = db.query(Stock).filter(Stock.symbol == symbol.upper()).first()
    if stock:
        return stock

    ticker = yf.Ticker(symbol)
    info = ticker.info or {}

    stock = Stock(
        symbol=symbol.upper(),
        company_name=info.get("longName") or info.get("shortName"),
        sector=info.get("sector"),
        industry=info.get("industry"),
    )
    db.add(stock)
    db.commit()
    db.refresh(stock)
    return stock


def fetch_prices_yfinance(db: Session, symbol: str, period: str = "2y") -> int:
    stock = get_or_create_stock(db, symbol)
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, auto_adjust=True)

    if df.empty:
        return 0

    df.index = pd.to_datetime(df.index).date
    rows_upserted = 0

    for price_date, row in df.iterrows():
        stmt = (
            insert(StockPrice)
            .values(
                stock_id=stock.id,
                price_date=price_date,
                open=float(row["Open"]) if not pd.isna(row["Open"]) else None,
                high=float(row["High"]) if not pd.isna(row["High"]) else None,
                low=float(row["Low"]) if not pd.isna(row["Low"]) else None,
                close=float(row["Close"]) if not pd.isna(row["Close"]) else None,
                adj_close=float(row["Close"]) if not pd.isna(row["Close"]) else None,
                volume=int(row["Volume"]) if not pd.isna(row["Volume"]) else None,
                source="yfinance",
            )
            .on_conflict_do_nothing(index_elements=["stock_id", "price_date", "source"])
        )
        db.execute(stmt)
        rows_upserted += 1

    db.commit()
    return rows_upserted


def fetch_prices_polygon(db: Session, symbol: str, from_date: date, to_date: date) -> int:
    if not settings.polygon_api_key:
        return 0

    stock = get_or_create_stock(db, symbol)
    url = (
        f"https://api.polygon.io/v2/aggs/ticker/{symbol.upper()}/range/1/day"
        f"/{from_date}/{to_date}?adjusted=true&sort=asc&limit=5000"
        f"&apiKey={settings.polygon_api_key}"
    )
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    if data.get("resultsCount", 0) == 0:
        return 0

    rows_upserted = 0
    for bar in data["results"]:
        price_date = date.fromtimestamp(bar["t"] / 1000)
        stmt = (
            insert(StockPrice)
            .values(
                stock_id=stock.id,
                price_date=price_date,
                open=bar.get("o"),
                high=bar.get("h"),
                low=bar.get("l"),
                close=bar.get("c"),
                adj_close=bar.get("c"),
                volume=bar.get("v"),
                source="polygon",
            )
            .on_conflict_do_nothing(index_elements=["stock_id", "price_date", "source"])
        )
        db.execute(stmt)
        rows_upserted += 1

    db.commit()
    return rows_upserted


def get_price_dataframe(db: Session, stock_id: int, limit: int = 500) -> pd.DataFrame:
    rows = (
        db.query(StockPrice)
        .filter(StockPrice.stock_id == stock_id, StockPrice.source == "yfinance")
        .order_by(StockPrice.price_date.asc())
        .limit(limit)
        .all()
    )
    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(
        [
            {
                "date": r.price_date,
                "open": float(r.open or 0),
                "high": float(r.high or 0),
                "low": float(r.low or 0),
                "close": float(r.close or 0),
                "volume": int(r.volume or 0),
            }
            for r in rows
        ]
    ).set_index("date")
