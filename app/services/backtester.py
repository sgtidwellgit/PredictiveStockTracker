"""
Backtesting service.

record_signal_outcome()  — called immediately after a BUY/SELL signal is stored.
score_pending_outcomes() — called on startup / by the API; fills in actual prices.
get_summary()            — aggregate win rates, score-vs-return analysis.
get_symbol_outcomes()    — per-symbol outcome history.
"""
from __future__ import annotations
import logging
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import exists
from sqlalchemy.orm import Session

from app.models.signal_outcome import SignalOutcome
from app.models.signal import Signal
from app.models.price import StockPrice
from app.models.stock import Stock

logger = logging.getLogger(__name__)


def backfill_signal_outcomes(db: Session) -> int:
    """
    Create SignalOutcome records for any BUY/SELL signals that don't have one.
    Safe to call multiple times — only creates missing records.
    Covers signals generated before the backtester was wired in.
    """
    signals = (
        db.query(Signal)
        .filter(
            Signal.signal.in_(("BUY", "SELL")),
            ~exists().where(SignalOutcome.signal_id == Signal.id),
        )
        .all()
    )

    stock_cache: dict[int, str] = {}
    created = 0
    for sig in signals:
        try:
            if sig.stock_id not in stock_cache:
                row = db.query(Stock).filter(Stock.id == sig.stock_id).first()
                stock_cache[sig.stock_id] = row.symbol if row else ""
            symbol = stock_cache[sig.stock_id]

            # Use stored target_date; fall back to generated_at + 5 days
            target_date = sig.target_date
            if target_date is None and sig.generated_at:
                target_date = sig.generated_at.date() + timedelta(days=5)

            db.add(SignalOutcome(
                signal_id   = sig.id,
                stock_id    = sig.stock_id,
                symbol      = symbol,
                generated_at= sig.generated_at,
                horizon_days= 5,
                signal_value= sig.signal,
                score       = sig.score,
                entry_price = sig.current_price,
                target_price= sig.target_price,
                stop_loss   = sig.stop_loss,
                target_date = target_date,
            ))
            created += 1
        except Exception as e:
            logger.warning("Backfill failed for signal %s: %s", sig.id, e)

    if created:
        try:
            db.commit()
            logger.info("Backfilled %d signal outcome(s)", created)
        except Exception:
            db.rollback()

    return created


def record_signal_outcome(
    db: Session,
    signal_row: Signal,
    signal_data: dict,
    symbol: str = "",
) -> None:
    """
    Create a SignalOutcome immediately after a BUY or SELL signal is persisted.
    HOLD and do-not-trade states are skipped — there is no trade to score.
    """
    sig_value = signal_data.get("signal", "")
    if sig_value not in ("BUY", "SELL"):
        return

    target_date_str = signal_data.get("target_date")
    try:
        target_date = date.fromisoformat(target_date_str) if target_date_str else None
    except Exception:
        target_date = None

    try:
        db.add(SignalOutcome(
            signal_id=signal_row.id,
            stock_id=signal_row.stock_id,
            symbol=symbol,
            generated_at=datetime.now(tz=timezone.utc),
            horizon_days=5,
            signal_value=sig_value,
            score=signal_data.get("score"),
            entry_price=signal_data.get("current_price"),
            target_price=signal_data.get("target_price"),
            stop_loss=signal_data.get("stop_loss"),
            target_date=target_date,
        ))
        db.flush()
    except Exception as e:
        logger.warning(f"Failed to record signal outcome for signal {signal_row.id}: {e}")


def score_pending_outcomes(db: Session) -> int:
    """
    Find unscored outcomes whose target_date has passed.
    Uses the full OHLC path between entry date and target date:
      BUY:  hit_target if max(high) >= target;  hit_stop if min(low) <= stop
      SELL: hit_target if min(low)  <= target;  hit_stop if max(high) >= stop
    This is more realistic than checking only the close price on the horizon date,
    because a stop can be hit intraday without showing in end-of-day prices.
    """
    today = date.today()
    pending = (
        db.query(SignalOutcome)
        .filter(
            SignalOutcome.actual_price_at_horizon.is_(None),
            SignalOutcome.target_date.isnot(None),
            SignalOutcome.target_date <= today,
        )
        .all()
    )

    scored = 0
    for outcome in pending:
        try:
            scored += _score_outcome_ohlc(db, outcome)
        except Exception as e:
            logger.warning(f"Failed to score outcome {outcome.id}: {e}")

    if scored:
        try:
            db.commit()
        except Exception:
            db.rollback()

    return scored


def rescore_with_ohlc(db: Session) -> int:
    """
    Re-score ALL existing signal outcomes using the full high/low path.
    Call this once after upgrading from close-only scoring to OHLC scoring.
    Safe to re-run — only updates hit_target, hit_stop, and actual_price fields.
    """
    all_outcomes = (
        db.query(SignalOutcome)
        .filter(
            SignalOutcome.target_date.isnot(None),
            SignalOutcome.target_date <= date.today(),
        )
        .all()
    )

    updated = 0
    for outcome in all_outcomes:
        try:
            updated += _score_outcome_ohlc(db, outcome)
        except Exception as e:
            logger.warning(f"Rescore failed for outcome {outcome.id}: {e}")

    if updated:
        try:
            db.commit()
        except Exception:
            db.rollback()

    return updated


def _score_outcome_ohlc(db: Session, outcome: SignalOutcome) -> int:
    """
    Score one outcome using the full OHLC path between entry date and target_date.
    Returns 1 if the outcome was updated, 0 if skipped (no price data).
    """
    entry_date = outcome.generated_at.date() if outcome.generated_at else None
    if entry_date is None:
        return 0

    prices = (
        db.query(StockPrice)
        .filter(
            StockPrice.stock_id == outcome.stock_id,
            StockPrice.price_date >= entry_date,
            StockPrice.price_date <= outcome.target_date,
            StockPrice.source == "yfinance",
        )
        .order_by(StockPrice.price_date.asc())
        .all()
    )

    if not prices:
        return 0

    highs = [float(p.high) for p in prices if p.high is not None]
    lows  = [float(p.low)  for p in prices if p.low  is not None]
    max_high = max(highs) if highs else None
    min_low  = min(lows)  if lows  else None
    actual   = float(prices[-1].close) if prices[-1].close is not None else None

    if actual is None:
        return 0

    entry  = float(outcome.entry_price) if outcome.entry_price is not None else None
    target = float(outcome.target_price) if outcome.target_price is not None else None
    stop   = float(outcome.stop_loss)   if outcome.stop_loss   is not None else None

    outcome.actual_price_at_horizon = actual
    outcome.scored_at = datetime.now(tz=timezone.utc)

    if entry and entry != 0:
        outcome.return_pct = round((actual - entry) / entry * 100, 4)

    if outcome.signal_value == "BUY":
        outcome.hit_target = bool(target is not None and max_high is not None and max_high >= target)
        outcome.hit_stop   = bool(stop   is not None and min_low  is not None and min_low  <= stop)
    elif outcome.signal_value == "SELL":
        outcome.hit_target = bool(target is not None and min_low  is not None and min_low  <= target)
        outcome.hit_stop   = bool(stop   is not None and max_high is not None and max_high >= stop)

    return 1


def get_summary(db: Session) -> dict:
    """Aggregate backtesting statistics across all scored outcomes."""
    all_outcomes = (
        db.query(SignalOutcome)
        .filter(SignalOutcome.actual_price_at_horizon.isnot(None))
        .all()
    )
    pending_count = db.query(SignalOutcome).filter(
        SignalOutcome.actual_price_at_horizon.is_(None)
    ).count()

    if not all_outcomes:
        return {
            "total_scored": 0,
            "pending_scoring": pending_count,
            "message": "No scored outcomes yet — outcomes are scored once the horizon date passes.",
        }

    buy_o  = [o for o in all_outcomes if o.signal_value == "BUY"]
    sell_o = [o for o in all_outcomes if o.signal_value == "SELL"]

    def _stats(rows: list) -> dict:
        if not rows:
            return {"count": 0}
        hits    = sum(1 for o in rows if o.hit_target)
        stops   = sum(1 for o in rows if o.hit_stop)
        returns = [float(o.return_pct) for o in rows if o.return_pct is not None]
        return {
            "count":          len(rows),
            "hit_target_pct": round(hits  / len(rows) * 100, 1),
            "hit_stop_pct":   round(stops / len(rows) * 100, 1),
            "avg_return_pct": round(sum(returns) / len(returns), 2) if returns else None,
            "win_rate_pct":   round(sum(1 for r in returns if r > 0) / len(returns) * 100, 1) if returns else None,
        }

    # Score-bucket analysis: does score ≥ 90 actually beat score ≥ 77?
    buckets: dict[str, list[float]] = {}
    for o in all_outcomes:
        if o.score is None or o.return_pct is None:
            continue
        lo = int(float(o.score) // 10) * 10
        bucket = f"{lo}-{lo + 9}"
        buckets.setdefault(bucket, []).append(float(o.return_pct))

    score_analysis = {
        b: {
            "count":          len(v),
            "avg_return_pct": round(sum(v) / len(v), 2),
            "win_rate_pct":   round(sum(1 for r in v if r > 0) / len(v) * 100, 1),
        }
        for b, v in sorted(buckets.items())
    }

    return {
        "total_scored":     len(all_outcomes),
        "pending_scoring":  pending_count,
        "buy":              _stats(buy_o),
        "sell":             _stats(sell_o),
        "score_vs_return":  score_analysis,
    }


def get_recent_outcomes(db: Session, limit: int = 100) -> list[dict]:
    """Return the most recent scored outcomes across all symbols."""
    outcomes = (
        db.query(SignalOutcome)
        .filter(SignalOutcome.actual_price_at_horizon.isnot(None))
        .order_by(SignalOutcome.scored_at.desc())
        .limit(limit)
        .all()
    )
    return [_outcome_to_dict(o) for o in outcomes]


def get_symbol_outcomes(db: Session, symbol: str, limit: int = 50) -> list[dict]:
    """Return scored and pending outcomes for one symbol."""
    outcomes = (
        db.query(SignalOutcome)
        .filter(SignalOutcome.symbol == symbol.upper())
        .order_by(SignalOutcome.generated_at.desc())
        .limit(limit)
        .all()
    )
    return [_outcome_to_dict(o) for o in outcomes]


def _outcome_to_dict(o: SignalOutcome) -> dict:
    return {
        "id":                       o.id,
        "symbol":                   o.symbol,
        "generated_at":             o.generated_at.isoformat() if o.generated_at else None,
        "target_date":              str(o.target_date) if o.target_date else None,
        "scored_at":                o.scored_at.isoformat() if o.scored_at else None,
        "signal":                   o.signal_value,
        "score":                    float(o.score) if o.score else None,
        "entry_price":              float(o.entry_price) if o.entry_price else None,
        "target_price":             float(o.target_price) if o.target_price else None,
        "stop_loss":                float(o.stop_loss) if o.stop_loss else None,
        "actual_price_at_horizon":  float(o.actual_price_at_horizon) if o.actual_price_at_horizon else None,
        "hit_target":               o.hit_target,
        "hit_stop":                 o.hit_stop,
        "return_pct":               float(o.return_pct) if o.return_pct else None,
        "status":                   "scored" if o.actual_price_at_horizon else "pending",
    }
