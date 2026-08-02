"""
Financial Modeling Prep (FMP) API integration.
250 calls/day budget — every public function checks the daily counter before calling.

Feeds into:
  sentiment pipeline  → analyst grades, social sentiment, stock news
  signal engine       → earnings surprises (beat_rate), analyst estimates (consensus)
  fundamentals        → key metrics TTM (ROIC, FCF yield, EV/EBITDA)
  LLM pipeline        → earnings call transcripts (full text)
"""
from __future__ import annotations
import logging
import time
from datetime import date, datetime, timezone
from functools import wraps

import requests
from sqlalchemy.orm import Session

from app.config import settings

logger = logging.getLogger(__name__)

BASE    = "https://financialmodelingprep.com/api"
_DAILY_LIMIT = 240          # leave 10 as safety buffer
_CACHE:  dict[str, dict] = {}
_COUNTER: dict[str, int]  = {}   # {"date": "2026-05-29", "count": 0}


# ── Call counter ──────────────────────────────────────────────────────────────

def _remaining() -> int:
    today = str(date.today())
    if _COUNTER.get("date") != today:
        _COUNTER["date"]  = today
        _COUNTER["count"] = 0
    return _DAILY_LIMIT - _COUNTER["count"]


def _charge(n: int = 1) -> bool:
    """Deduct n calls. Returns False if budget exhausted."""
    today = str(date.today())
    if _COUNTER.get("date") != today:
        _COUNTER["date"]  = today
        _COUNTER["count"] = 0
    if _COUNTER["count"] + n > _DAILY_LIMIT:
        logger.warning("FMP daily call budget exhausted (%d/%d)", _COUNTER["count"], _DAILY_LIMIT)
        return False
    _COUNTER["count"] += n
    logger.debug("FMP calls used today: %d/%d", _COUNTER["count"], _DAILY_LIMIT)
    return True


def get_call_usage() -> dict:
    _remaining()   # ensure initialised
    return {"used": _COUNTER["count"], "limit": _DAILY_LIMIT, "remaining": _remaining()}


# ── HTTP helper ───────────────────────────────────────────────────────────────

def _get(path: str, params: dict | None = None, ttl: int = 3600) -> dict | list | None:
    """Cached GET. Returns parsed JSON or None on error."""
    key = path + str(sorted((params or {}).items()))
    cached = _CACHE.get(key, {})
    if time.time() - cached.get("ts", 0) < ttl:
        return cached.get("data")

    if not _charge():
        return None

    url = f"{BASE}{path}"
    p   = {"apikey": settings.fmp_api_key, **(params or {})}
    try:
        resp = requests.get(url, params=p, timeout=15)
        if resp.status_code == 429:
            logger.warning("FMP rate limited")
            return None
        if resp.status_code != 200:
            logger.warning("FMP %s returned %s", path, resp.status_code)
            return None
        data = resp.json()
        _CACHE[key] = {"data": data, "ts": time.time()}
        return data
    except Exception as e:
        logger.warning("FMP request failed %s: %s", path, e)
        return None


def _is_configured() -> bool:
    return bool(settings.fmp_api_key and settings.fmp_api_key not in ("", "your_key_here"))


# ── 1. Analyst Grades ─────────────────────────────────────────────────────────

def get_analyst_grades(symbol: str, limit: int = 20) -> list[dict]:
    """
    Recent analyst rating actions: upgrades, downgrades, reiterations.
    Returns list of {date, gradingCompany, previousGrade, newGrade, action}.
    """
    if not _is_configured():
        return []
    data = _get(f"/v3/grade/{symbol.upper()}", {"limit": limit}, ttl=3600 * 4)
    return data if isinstance(data, list) else []


# ── 2. Earnings Surprises ────────────────────────────────────────────────────

def get_earnings_surprises(symbol: str, limit: int = 12) -> list[dict]:
    """
    Historical EPS beat/miss records.
    Returns list of {date, actualEarningResult, estimatedEarning}.
    """
    if not _is_configured():
        return []
    data = _get(f"/v3/earnings-surprises/{symbol.upper()}", {"limit": limit}, ttl=3600 * 12)
    return data if isinstance(data, list) else []


def compute_beat_rate(symbol: str) -> float | None:
    """Return fraction of last 8 quarters where EPS beat estimate. None if no data."""
    surprises = get_earnings_surprises(symbol, limit=8)
    if not surprises:
        return None
    beats = sum(
        1 for s in surprises
        if s.get("actualEarningResult") is not None
        and s.get("estimatedEarning") is not None
        and float(s["actualEarningResult"]) > float(s["estimatedEarning"])
    )
    return round(beats / len(surprises), 3)


# ── 3. Analyst Estimates (consensus) ─────────────────────────────────────────

def get_analyst_estimates(symbol: str, limit: int = 4) -> list[dict]:
    """
    Forward consensus EPS and revenue estimates by quarter/year.
    Returns list of {date, estimatedEpsAvg, estimatedRevenueAvg, numberAnalystEstimatedEps}.
    """
    if not _is_configured():
        return []
    data = _get(f"/v3/analyst-estimates/{symbol.upper()}", {"limit": limit, "period": "quarter"}, ttl=3600 * 12)
    return data if isinstance(data, list) else []


# ── 4. Key Metrics TTM ────────────────────────────────────────────────────────

def get_key_metrics_ttm(symbol: str) -> dict:
    """
    Trailing-twelve-month fundamental metrics.
    Includes: roicTTM, fcfYieldTTM, peRatioTTM, evToEbitdaTTM,
              revenuePerShareTTM, netIncomePerShareTTM, debtToEquityTTM,
              dividendYieldTTM, priceToBookRatioTTM, currentRatioTTM.
    """
    if not _is_configured():
        return {}
    data = _get(f"/v3/key-metrics-ttm/{symbol.upper()}", ttl=3600 * 12)
    if isinstance(data, list) and data:
        return data[0]
    return {}


# ── 5. Social Sentiment ───────────────────────────────────────────────────────

def get_social_sentiment(symbol: str) -> list[dict]:
    """
    Aggregated Twitter/StockTwits sentiment metrics.
    Returns list of {date, stocktwitsPosts, twitterPosts,
                     stocktwitsComments, twitterComments,
                     stocktwitsSentiment, twitterSentiment}.
    """
    if not _is_configured():
        return []
    data = _get(f"/v4/social-sentiment", {"symbol": symbol.upper(), "limit": 5}, ttl=3600 * 2)
    return data if isinstance(data, list) else []


# ── 6. Earnings Call Transcripts ──────────────────────────────────────────────

def get_transcript(symbol: str, year: int, quarter: int) -> str:
    """
    Full earnings call transcript text for LLM analysis.
    Returns the transcript string, or "" if unavailable.
    """
    if not _is_configured():
        return ""
    data = _get(
        f"/v3/earning_call_transcript/{symbol.upper()}",
        {"year": year, "quarter": quarter},
        ttl=3600 * 24 * 7,   # transcripts don't change — cache a week
    )
    if isinstance(data, list) and data:
        return data[0].get("content", "")
    return ""


def get_latest_transcript(symbol: str) -> str:
    """Fetch the most recent available transcript (checks last 4 quarters)."""
    if not _is_configured():
        return ""
    today = date.today()
    year  = today.year
    for q_offset in range(4):
        quarter = ((today.month - 1) // 3 + 1) - q_offset
        y       = year
        if quarter <= 0:
            quarter += 4
            y       -= 1
        text = get_transcript(symbol, y, quarter)
        if text:
            return text
    return ""


# ── 7. Stock News ─────────────────────────────────────────────────────────────

def get_stock_news(symbol: str, limit: int = 20) -> list[dict]:
    """
    Financial news articles for a specific ticker.
    Returns list of {publishedDate, title, text, url, site}.
    """
    if not _is_configured():
        return []
    data = _get(
        "/v3/stock_news",
        {"tickers": symbol.upper(), "limit": limit},
        ttl=3600,
    )
    return data if isinstance(data, list) else []


# ── Sentiment integrations ────────────────────────────────────────────────────

def fetch_fmp_grades_sentiment(db: Session, stock) -> int:
    """Store analyst grade changes as sentiment records."""
    from app.models.sentiment import SentimentRecord
    from app.services.investing_com import _score_analyst

    grades = get_analyst_grades(stock.symbol, limit=15)
    if not grades:
        return 0

    saved = 0
    for g in grades:
        action    = g.get("action", "")
        new_grade = g.get("newGrade", "")
        prev      = g.get("previousGrade", "")
        firm      = g.get("gradingCompany", "")
        title     = f"{firm} {action} {stock.symbol}: {prev} → {new_grade}".strip()

        score, magnitude = _score_analyst(title)
        if score == 0.0:
            # Fallback: inspect grade text directly
            grade_l = new_grade.lower()
            if any(w in grade_l for w in ("buy", "outperform", "overweight", "strong buy")):
                score, magnitude = 0.70, 0.70
            elif any(w in grade_l for w in ("sell", "underperform", "underweight")):
                score, magnitude = -0.70, 0.70
            elif any(w in grade_l for w in ("hold", "neutral", "market perform", "equal")):
                score, magnitude = -0.10, 0.10

        pub = None
        raw = g.get("date", "")
        if raw:
            try:
                pub = datetime.fromisoformat(raw).replace(tzinfo=timezone.utc)
            except ValueError:
                pass

        db.add(SentimentRecord(
            stock_id        = stock.id,
            source          = "fmp_analyst",
            sentiment_score = round(score, 4),
            magnitude       = round(magnitude, 4),
            headline        = title[:500],
            published_at    = pub,
        ))
        saved += 1

    if saved:
        db.commit()
    return saved


def fetch_fmp_social_sentiment(db: Session, stock) -> int:
    """Store FMP social sentiment (Twitter + StockTwits aggregate)."""
    from app.models.sentiment import SentimentRecord

    rows = get_social_sentiment(stock.symbol)
    if not rows:
        return 0

    # Use the most recent data point
    row = rows[0]
    st_sent  = row.get("stocktwitsSentiment")
    tw_sent  = row.get("twitterSentiment")
    st_posts = row.get("stocktwitsPosts", 0) or 0
    tw_posts = row.get("twitterPosts",    0) or 0

    scores, weights = [], []
    if st_sent is not None and st_posts:
        scores.append(float(st_sent))
        weights.append(min(st_posts, 500))
    if tw_sent is not None and tw_posts:
        scores.append(float(tw_sent))
        weights.append(min(tw_posts, 500))

    if not scores:
        return 0

    avg   = sum(s * w for s, w in zip(scores, weights)) / sum(weights)
    # FMP social sentiment is 0-1 (bullish ratio) — remap to -1..1
    score = round((avg - 0.5) * 2, 4)
    total = st_posts + tw_posts

    db.add(SentimentRecord(
        stock_id        = stock.id,
        source          = "fmp_social",
        sentiment_score = score,
        magnitude       = round(abs(score), 4),
        headline        = f"FMP social: {st_posts} StockTwits + {tw_posts} Twitter posts",
        published_at    = datetime.now(tz=timezone.utc),
    ))
    db.commit()
    return 1


def fetch_fmp_news_sentiment(db: Session, stock) -> int:
    """Score FMP stock news articles with FinBERT/VADER."""
    from app.models.sentiment import SentimentRecord
    from app.services.sentiment import _score

    articles = get_stock_news(stock.symbol, limit=15)
    if not articles:
        return 0

    saved = 0
    for a in articles:
        title = (a.get("title") or "").strip()
        body  = (a.get("text")  or "").strip()
        text  = f"{title} {body[:300]}".strip() if body else title
        if not text:
            continue

        score, magnitude = _score(text)
        pub = None
        raw = a.get("publishedDate", "")
        if raw:
            try:
                pub = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            except ValueError:
                pass

        db.add(SentimentRecord(
            stock_id        = stock.id,
            source          = "fmp_news",
            sentiment_score = score,
            magnitude       = magnitude,
            headline        = title[:500],
            url             = a.get("url"),
            published_at    = pub,
        ))
        saved += 1

    if saved:
        db.commit()
    return saved
