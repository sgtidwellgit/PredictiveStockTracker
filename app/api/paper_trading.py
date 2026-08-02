from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import get_db
from app.services import paper_trading as pt

router = APIRouter(prefix="/api/paper", tags=["paper_trading"])


class OpenTradeRequest(BaseModel):
    symbol:        str
    direction:     str          # BUY | SELL
    entry_price:   float
    stop_loss:     float | None = None
    target_price:  float | None = None
    position_size: float        = 1000.0


@router.get("/positions")
def get_positions(db: Session = Depends(get_db)):
    return pt.get_open_trades(db)


@router.get("/history")
def get_history(limit: int = 100, db: Session = Depends(get_db)):
    return pt.get_closed_trades(db, limit=limit)


@router.get("/stats")
def get_stats(db: Session = Depends(get_db)):
    return pt.get_stats(db)


@router.post("/close/{trade_id}")
def close_trade(trade_id: int, db: Session = Depends(get_db)):
    trade = pt.close_trade_manual(db, trade_id)
    if not trade:
        raise HTTPException(status_code=404, detail="Trade not found or already closed")
    return pt._to_dict(trade)


@router.post("/check")
def check_trades(db: Session = Depends(get_db)):
    """Manually trigger stop/target/expiry checks for all open trades."""
    closed = pt.check_and_close_trades(db)
    return {"trades_closed": closed}
