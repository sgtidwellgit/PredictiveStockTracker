"""
Paper Trade Ledger.
Opens a simulated trade from any BUY/SELL signal; closes it when stop, target,
or expiry is hit. All prices come from the DB (no live feed required).
Default position size: $1,000 per trade (configurable per call).
"""
from __future__ import annotations
import logging
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models.paper_trade import PaperTrade
from app.models.price import StockPrice
from app.models.stock import Stock

logger = logging.getLogger(__name__)

DEFAULT_POSITION_SIZE = 1_000.0   # dollars per trade


def open_trade(db: Session, signal_data: dict, stock_id: int,
               position_size: float = DEFAULT_POSITION_SIZE) -> PaperTrade | None:
    """Open a paper trade from a BUY or SELL signal dict."""
    direction = signal_data.get("signal")
    if direction not in ("BUY", "SELL"):
        return None

    entry = signal_data.get("current_price")
    if not entry:
        return None

    shares = round(position_size / float(entry), 4)
    stock  = db.query(Stock).filter(Stock.id == stock_id).first()

    trade = PaperTrade(
        signal_id     = signal_data.get("signal_db_id"),
        stock_id      = stock_id,
        symbol        = stock.symbol if stock else "?",
        direction     = direction,
        entry_price   = round(float(entry), 4),
        position_size = round(position_size, 2),
        shares        = shares,
        stop_loss     = signal_data.get("stop_loss"),
        target_price  = signal_data.get("target_price"),
        is_open       = True,
    )
    db.add(trade)
    db.commit()
    db.refresh(trade)
    logger.info("Paper trade opened: %s %s @ $%.4f (size $%.0f)",
                direction, stock.symbol if stock else stock_id, entry, position_size)
    return trade


def check_and_close_trades(db: Session) -> int:
    """
    Check all open trades against the latest DB price.
    Closes with STOP_HIT, TARGET_HIT, or EXPIRED (>30 days open).
    Returns the number of trades closed.
    """
    open_trades = db.query(PaperTrade).filter(PaperTrade.is_open == True).all()
    closed = 0

    for trade in open_trades:
        latest = (
            db.query(StockPrice)
            .filter(StockPrice.stock_id == trade.stock_id, StockPrice.source == "yfinance")
            .order_by(StockPrice.price_date.desc())
            .first()
        )
        if not latest:
            continue

        current = float(latest.close)
        entry   = float(trade.entry_price)
        stop    = float(trade.stop_loss)   if trade.stop_loss   else None
        target  = float(trade.target_price) if trade.target_price else None
        now     = datetime.now(tz=timezone.utc)
        age_days = (now - trade.opened_at.replace(tzinfo=timezone.utc) if trade.opened_at.tzinfo is None
                    else now - trade.opened_at).days

        reason = None
        if trade.direction == "BUY":
            if stop   and current <= stop:   reason = "STOP_HIT"
            elif target and current >= target: reason = "TARGET_HIT"
        else:  # SELL (short)
            if stop   and current >= stop:   reason = "STOP_HIT"
            elif target and current <= target: reason = "TARGET_HIT"

        if reason is None and age_days >= 30:
            reason = "EXPIRED"

        if reason:
            _close_trade(db, trade, current, reason, now)
            closed += 1

    return closed


def _close_trade(db: Session, trade: PaperTrade, exit_price: float,
                 reason: str, closed_at: datetime) -> None:
    entry = float(trade.entry_price)
    if trade.direction == "BUY":
        pnl_pct = (exit_price - entry) / entry
    else:
        pnl_pct = (entry - exit_price) / entry

    pnl_dollars = pnl_pct * float(trade.position_size)

    trade.exit_price  = round(exit_price, 4)
    trade.exit_reason = reason
    trade.closed_at   = closed_at
    trade.pnl_pct     = round(pnl_pct * 100, 4)
    trade.pnl_dollars = round(pnl_dollars, 2)
    trade.is_open     = False
    db.commit()
    logger.info("Paper trade closed: %s %s @ $%.4f — %s  PnL: %.2f%%",
                trade.direction, trade.symbol, exit_price, reason, pnl_pct * 100)


def close_trade_manual(db: Session, trade_id: int) -> PaperTrade | None:
    trade = db.query(PaperTrade).filter(PaperTrade.id == trade_id).first()
    if not trade or not trade.is_open:
        return None
    latest = (
        db.query(StockPrice)
        .filter(StockPrice.stock_id == trade.stock_id, StockPrice.source == "yfinance")
        .order_by(StockPrice.price_date.desc())
        .first()
    )
    price = float(latest.close) if latest else float(trade.entry_price)
    _close_trade(db, trade, price, "MANUAL", datetime.now(tz=timezone.utc))
    return trade


def get_open_trades(db: Session) -> list[dict]:
    trades = db.query(PaperTrade).filter(PaperTrade.is_open == True).order_by(PaperTrade.opened_at.desc()).all()
    return [_to_dict(t) for t in trades]


def get_closed_trades(db: Session, limit: int = 100) -> list[dict]:
    trades = (db.query(PaperTrade).filter(PaperTrade.is_open == False)
              .order_by(PaperTrade.closed_at.desc()).limit(limit).all())
    return [_to_dict(t) for t in trades]


def get_stats(db: Session) -> dict:
    closed = db.query(PaperTrade).filter(PaperTrade.is_open == False).all()
    if not closed:
        return {"total_trades": 0, "win_rate": None, "avg_pnl_pct": None, "total_pnl_dollars": 0.0}

    winners = [t for t in closed if (t.pnl_pct or 0) > 0]
    total_pnl = sum(float(t.pnl_dollars or 0) for t in closed)
    avg_pnl   = sum(float(t.pnl_pct or 0) for t in closed) / len(closed)

    by_reason = {}
    for t in closed:
        r = t.exit_reason or "UNKNOWN"
        by_reason[r] = by_reason.get(r, 0) + 1

    return {
        "total_trades":    len(closed),
        "open_trades":     db.query(PaperTrade).filter(PaperTrade.is_open == True).count(),
        "win_rate":        round(len(winners) / len(closed), 3),
        "avg_pnl_pct":     round(avg_pnl, 3),
        "total_pnl_dollars": round(total_pnl, 2),
        "exits_by_reason": by_reason,
    }


def _to_dict(t: PaperTrade) -> dict:
    return {
        "id":            t.id,
        "symbol":        t.symbol,
        "direction":     t.direction,
        "opened_at":     str(t.opened_at),
        "entry_price":   float(t.entry_price) if t.entry_price else None,
        "position_size": float(t.position_size) if t.position_size else None,
        "shares":        float(t.shares) if t.shares else None,
        "stop_loss":     float(t.stop_loss) if t.stop_loss else None,
        "target_price":  float(t.target_price) if t.target_price else None,
        "closed_at":     str(t.closed_at) if t.closed_at else None,
        "exit_price":    float(t.exit_price) if t.exit_price else None,
        "exit_reason":   t.exit_reason,
        "pnl_pct":       float(t.pnl_pct) if t.pnl_pct else None,
        "pnl_dollars":   float(t.pnl_dollars) if t.pnl_dollars else None,
        "is_open":       t.is_open,
    }
