"""
Learns sentiment source weights from backtesting outcomes.
Falls back to hand-tuned defaults until ≥ MIN_OUTCOMES scored outcomes exist.

Weight update logic (simple and inspectable):
  For each source: when that source voted in the same direction as the signal,
  did the trade win?  Sources with higher win rates get higher weights.
  Weights are bounded to [0.1, 3.0] to prevent any single source from dominating.
"""
from __future__ import annotations
import logging
import time
from datetime import timedelta
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

MIN_OUTCOMES = 30   # need this many scored outcomes before deviating from defaults
MIN_SOURCE_SAMPLES = 10  # need this many per-source samples before adjusting that source

# Hand-tuned defaults — used until enough backtesting history exists
DEFAULT_WEIGHTS: dict[str, float] = {
    "llm_analysis":          2.5,   # contextual synthesis across all sources
    "fmp_analyst":           2.5,   # FMP analyst grade changes (structured, reliable)
    "investing_analyst":     2.5,   # analyst upgrades/downgrades — very high signal
    "investing_earnings":    2.0,   # earnings beats/misses
    "investing_insider":     1.8,   # insider buy/sell transactions
    "investing_transcripts": 1.5,   # earnings call summaries
    "edgar_8k":              2.0,
    "put_call_ratio":        2.0,
    "stocktwits":            1.5,
    "reddit/wallstreetbets": 1.4,
    "reddit/options":        1.3,
    "alphavantage":          1.3,
    "reddit/stocks":         1.2,
    "reddit/investing":      1.2,
    "reddit/StockMarket":    1.2,
    "fear_greed":            1.1,
    "google_trends":         1.0,
    "fmp_social":            1.6,   # Twitter + StockTwits aggregate
    "fmp_news":              1.2,   # FMP financial news (body text available)
    "investing_company":     1.3,
    "marketwatch":           1.2,
    "newsapi":               1.0,
    "yfinance_news":         1.0,
}

_CACHE: dict = {}
_TTL = 3600 * 24   # recompute learned weights once per day


def get_weights(db: Session) -> dict[str, float]:
    now = time.time()
    if "weights" in _CACHE and now - _CACHE.get("ts", 0) < _TTL:
        return _CACHE["weights"]

    weights = _compute(db)
    _CACHE["weights"]  = weights
    _CACHE["ts"]       = now
    return weights


def invalidate_cache() -> None:
    _CACHE.clear()


# ── Internal ──────────────────────────────────────────────────────────────────

def _compute(db: Session) -> dict[str, float]:
    try:
        from app.models.signal_outcome import SignalOutcome
        from app.models.sentiment import SentimentRecord

        count = db.query(SignalOutcome).filter(
            SignalOutcome.actual_price_at_horizon.isnot(None)
        ).count()

        if count < MIN_OUTCOMES:
            return dict(DEFAULT_WEIGHTS)

        outcomes = (
            db.query(SignalOutcome)
            .filter(SignalOutcome.actual_price_at_horizon.isnot(None))
            .all()
        )

        # For each source: collect returns when source agreed with signal direction
        source_data: dict[str, list[float]] = {}
        for outcome in outcomes:
            if outcome.return_pct is None:
                continue

            sent_records = (
                db.query(SentimentRecord)
                .filter(
                    SentimentRecord.stock_id   == outcome.stock_id,
                    SentimentRecord.published_at >= outcome.generated_at - timedelta(days=7),
                    SentimentRecord.published_at <= outcome.generated_at,
                )
                .all()
            )

            for sr in sent_records:
                score = float(sr.sentiment_score or 0)
                ret   = float(outcome.return_pct)

                # Only count when the source voted in the same direction as the signal
                if outcome.signal_value == "BUY" and score > 0.05:
                    source_data.setdefault(sr.source, []).append(ret)
                elif outcome.signal_value == "SELL" and score < -0.05:
                    source_data.setdefault(sr.source, []).append(-ret)  # inverted: profit on SELL = negative actual return

        learned: dict[str, float] = dict(DEFAULT_WEIGHTS)
        for src, returns in source_data.items():
            if len(returns) < MIN_SOURCE_SAMPLES:
                continue
            avg_ret = sum(returns) / len(returns)
            base    = DEFAULT_WEIGHTS.get(src, 1.0)
            # Adjustment: ±10% per 1% avg return, bounded
            adj = 1.0 + avg_ret / 10.0
            learned[src] = round(min(3.0, max(0.1, base * adj)), 3)

        return learned

    except Exception as e:
        logger.warning(f"Sentiment calibration failed, using defaults: {e}")
        return dict(DEFAULT_WEIGHTS)
