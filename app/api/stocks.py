from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.stock import Stock
from app.models.price import StockPrice
from app.services.data_fetcher import fetch_prices_yfinance, get_or_create_stock
from app.services.indicators import compute_and_store_indicators
from app.services.sentiment import fetch_all_sentiment
from app.services import fundamentals as fund_service

router = APIRouter(prefix="/api/stocks", tags=["stocks"])


@router.get("/")
def list_stocks(db: Session = Depends(get_db)):
    stocks = db.query(Stock).order_by(Stock.symbol).all()
    return [
        {"id": s.id, "symbol": s.symbol, "company": s.company_name, "sector": s.sector}
        for s in stocks
    ]


@router.post("/{symbol}/fetch")
def fetch_stock_data(symbol: str, period: str = "2y", db: Session = Depends(get_db)):
    try:
        rows = fetch_prices_yfinance(db, symbol.upper(), period=period)
        stock = db.query(Stock).filter(Stock.symbol == symbol.upper()).first()
        indicators = compute_and_store_indicators(db, stock.id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Best-effort — failures here never block price data
    sentiment_counts = {}
    try:
        sentiment_counts = fetch_all_sentiment(db, stock)
    except Exception:
        pass
    try:
        fund_service.fetch_and_store(db, stock.id, symbol.upper())
    except Exception:
        pass

    total_sentiment = sum(sentiment_counts.values())
    return {
        "symbol": symbol.upper(),
        "price_rows": rows,
        "indicator_rows": indicators,
        "sentiment_total": total_sentiment,
        "sentiment_by_source": sentiment_counts,
    }


@router.get("/{symbol}/prices")
def get_prices(symbol: str, limit: int = 252, db: Session = Depends(get_db)):
    stock = db.query(Stock).filter(Stock.symbol == symbol.upper()).first()
    if not stock:
        raise HTTPException(status_code=404, detail="Stock not found")

    prices = (
        db.query(StockPrice)
        .filter(StockPrice.stock_id == stock.id, StockPrice.source == "yfinance")
        .order_by(StockPrice.price_date.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "date": str(p.price_date),
            "open": float(p.open or 0),
            "high": float(p.high or 0),
            "low": float(p.low or 0),
            "close": float(p.close or 0),
            "volume": int(p.volume or 0),
        }
        for p in reversed(prices)
    ]


@router.get("/{symbol}/sentiment")
def get_sentiment(symbol: str, days: int = 7, db: Session = Depends(get_db)):
    from app.services.sentiment import get_aggregate_sentiment
    stock = db.query(Stock).filter(Stock.symbol == symbol.upper()).first()
    if not stock:
        raise HTTPException(status_code=404, detail="Stock not found")
    return get_aggregate_sentiment(db, stock.id, days=days)
