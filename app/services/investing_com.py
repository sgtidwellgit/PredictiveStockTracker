"""
Investing.com RSS sentiment feeds.

Five targeted feeds — each scored with the most appropriate method:
  analyst ratings  → rule-based (upgrade/downgrade/raise/cut keywords)
  insider trading  → rule-based (buy/sell + dollar amount)
  earnings news    → FinBERT/VADER (titles carry direction: "soars 30%", "tumbles 13%")
  earnings transcripts → FinBERT/VADER
  company news     → FinBERT/VADER

Company name matching: titles use full names ("Best Buy"), not tickers ("BBY").
We normalise both sides and match on significant name tokens.
"""
from __future__ import annotations
import re
import time
import logging
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests

logger = logging.getLogger(__name__)

# ── Feed URLs ─────────────────────────────────────────────────────────────────
FEEDS = {
    "investing_analyst":     "https://www.investing.com/rss/news_1061.rss",
    "investing_earnings":    "https://www.investing.com/rss/news_1062.rss",
    "investing_transcripts": "https://www.investing.com/rss/news_1063.rss",
    "investing_insider":     "https://www.investing.com/rss/news_357.rss",
    "investing_company":     "https://www.investing.com/rss/news_356.rss",
}

_CACHE: dict[str, dict] = {}
_TTL = 900   # 15 minutes per feed

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) StockTracker/2.0",
    "Accept": "application/rss+xml, application/xml, text/xml",
}

# ── RSS fetcher ───────────────────────────────────────────────────────────────

def _fetch_feed(url: str) -> list[dict]:
    import xml.etree.ElementTree as ET

    cached = _CACHE.get(url, {})
    if time.time() - cached.get("ts", 0) < _TTL and "items" in cached:
        return cached["items"]

    try:
        resp = requests.get(url, timeout=12, headers=_HEADERS)
        if resp.status_code != 200:
            logger.warning("investing.com feed %s returned %s", url, resp.status_code)
            return []
        root  = ET.fromstring(resp.content)
        items = []
        for item in root.iter("item"):
            title   = (item.findtext("title")       or "").strip()
            link    = (item.findtext("link")        or "").strip()
            pub_raw = (item.findtext("pubDate")     or "").strip()
            desc    = (item.findtext("description") or "").strip()
            guid    = (item.findtext("guid")        or "").strip()
            if title:
                items.append({
                    "title": title, "link": link,
                    "pubDate": pub_raw, "desc": desc, "guid": guid,
                })
        _CACHE[url] = {"items": items, "ts": time.time()}
        return items
    except Exception as e:
        logger.warning("Failed to fetch investing.com feed %s: %s", url, e)
        return []


def _parse_date(pub_raw: str) -> datetime | None:
    if not pub_raw:
        return None
    try:
        return parsedate_to_datetime(pub_raw).astimezone(timezone.utc)
    except Exception:
        pass
    try:
        return datetime.strptime(pub_raw[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except Exception:
        return None


# ── Company name matching ─────────────────────────────────────────────────────
_STRIP_SUFFIXES = re.compile(
    r"\b(inc|corp|ltd|llc|co|plc|group|holdings|technologies|technology|"
    r"international|enterprises|solutions|services|systems|financial|capital|"
    r"partners|management|resources|energy|health|healthcare|pharma|bio|"
    r"communications|electric|motors|networks|media|global|industries)\b\.?",
    re.IGNORECASE,
)

def _name_tokens(name: str) -> list[str]:
    """Return the significant words of a company name, lower-cased."""
    cleaned = _STRIP_SUFFIXES.sub(" ", name)
    tokens  = [w.strip("'\".,") for w in cleaned.split() if len(w) > 2]
    return [t.lower() for t in tokens if t]


def _matches_stock(title: str, symbol: str, company_name: str) -> bool:
    """True if the headline likely refers to this stock."""
    title_upper = title.upper()
    title_lower = title.lower()

    # Direct ticker match — "SATL", "(BBY)", "BBY stock"
    if re.search(rf'\b{re.escape(symbol)}\b', title_upper):
        return True
    # Parenthesised ticker: "(SATL)"
    if f"({symbol})" in title_upper:
        return True

    # Company name token match — at least 2 tokens must appear, or 1 if it's long (>6 chars)
    if company_name:
        tokens = _name_tokens(company_name)
        if tokens:
            long_tokens  = [t for t in tokens if len(t) > 6]
            short_tokens = [t for t in tokens if len(t) <= 6]
            matched_long  = sum(1 for t in long_tokens  if t in title_lower)
            matched_short = sum(1 for t in short_tokens if t in title_lower)
            if matched_long >= 1 or matched_short >= 2:
                return True

    return False


# ── Rule-based scorers ────────────────────────────────────────────────────────

_ANALYST_BULLISH = re.compile(
    r'\b(upgrade[sd]?|initiates?\s+(?:with\s+)?(?:buy|outperform|overweight|strong\s+buy)|'
    r'raises?\s+(?:price\s+)?target|raises?\s+(?:to\s+)?buy|'
    r'\boverweight\b|\boutperform\b|\bstrong\s+buy\b)\b', re.IGNORECASE
)
_ANALYST_BEARISH = re.compile(
    r'\b(downgrade[sd]?|cuts?\s+(?:price\s+)?target|lowers?\s+(?:price\s+)?target|'
    r'initiates?\s+(?:with\s+)?(?:sell|underperform|underweight)|'
    r'\bunderweight\b|\bunderperform\b|\bsell\s+rating\b)\b', re.IGNORECASE
)
_ANALYST_NEUTRAL = re.compile(
    r'\b(reiterates?|maintains?|hold|neutral|market\s+perform|equal\s+weight|in-?line)\b',
    re.IGNORECASE
)
_ANALYST_RAISE   = re.compile(r'\braises?\b', re.IGNORECASE)
_ANALYST_CUT     = re.compile(r'\b(cuts?|lowers?|reduces?)\b', re.IGNORECASE)


def _score_analyst(title: str) -> tuple[float, float]:
    if _ANALYST_BULLISH.search(title):
        # Upgrade or initiate-buy is very bullish
        return 0.80, 0.80
    if _ANALYST_BEARISH.search(title):
        return -0.80, 0.80
    if _ANALYST_NEUTRAL.search(title):
        # Reiterate hold is mildly negative (status quo when market wants upgrade)
        if re.search(r'\b(buy|outperform|overweight)\b', title, re.IGNORECASE):
            return 0.30, 0.30   # reiterate buy
        if re.search(r'\b(sell|underperform|underweight)\b', title, re.IGNORECASE):
            return -0.30, 0.30  # reiterate sell
        return -0.10, 0.10      # reiterate hold/neutral
    # Target raise/cut without explicit rating change
    if _ANALYST_RAISE.search(title):
        return 0.40, 0.40
    if _ANALYST_CUT.search(title):
        return -0.40, 0.40
    return 0.0, 0.0


_DOLLAR_RE = re.compile(r'\$([\d.]+)\s*(m|million|b|billion)?', re.IGNORECASE)


def _transaction_magnitude(title: str) -> float:
    """Return 0.5–0.9 based on dollar size of insider transaction."""
    m = _DOLLAR_RE.search(title)
    if not m:
        return 0.5
    amount = float(m.group(1))
    unit   = (m.group(2) or "").lower()
    if unit in ("b", "billion"):
        amount *= 1_000
    elif unit in ("m", "million"):
        pass
    else:
        amount /= 1_000_000   # assume raw dollars

    if amount >= 10:
        return 0.90
    if amount >= 1:
        return 0.75
    return 0.55


def _score_insider(title: str) -> tuple[float, float]:
    t = title.lower()
    mag = _transaction_magnitude(title)
    if re.search(r'\b(buy|buys|bought|purchase[sd]?|acqui(?:re|red))\b', t):
        return round(mag, 2), mag
    if re.search(r'\b(sell|sells|sold|dispose[sd]?)\b', t):
        # Insider sells are less bearish than buys are bullish — diversification reasons
        return round(-mag * 0.7, 2), round(mag * 0.7, 2)
    return 0.0, 0.0


# ── Per-source fetch functions ────────────────────────────────────────────────

def _fetch_source(
    db,
    stock,
    source_key: str,
    score_fn,        # callable(title, desc) -> (score, magnitude)
) -> int:
    from app.models.sentiment import SentimentRecord

    url   = FEEDS[source_key]
    items = _fetch_feed(url)
    sym   = stock.symbol.upper()
    name  = stock.company_name or ""
    saved = 0

    seen_guids: set[str] = set()

    for item in items:
        title = item["title"]
        if not _matches_stock(title, sym, name):
            continue

        guid = item["guid"]
        if guid and guid in seen_guids:
            continue
        if guid:
            seen_guids.add(guid)

        score, magnitude = score_fn(title, item.get("desc", ""))
        published = _parse_date(item["pubDate"])

        db.add(SentimentRecord(
            stock_id        = stock.id,
            source          = source_key,
            sentiment_score = round(score, 4),
            magnitude       = round(magnitude, 4),
            headline        = title[:500],
            url             = item.get("link"),
            published_at    = published,
        ))
        saved += 1

    if saved:
        db.commit()
    return saved


def _finbert_score(title: str, desc: str) -> tuple[float, float]:
    """FinBERT/VADER on title + description."""
    from app.services.sentiment import _score
    text = f"{title} {desc}".strip() if desc else title
    return _score(text)


def fetch_analyst_ratings(db, stock) -> int:
    return _fetch_source(
        db, stock, "investing_analyst",
        lambda title, desc: _score_analyst(title),
    )


def fetch_earnings(db, stock) -> int:
    return _fetch_source(db, stock, "investing_earnings",  _finbert_score)


def fetch_transcripts(db, stock) -> int:
    return _fetch_source(db, stock, "investing_transcripts", _finbert_score)


def fetch_insider(db, stock) -> int:
    return _fetch_source(
        db, stock, "investing_insider",
        lambda title, desc: _score_insider(title),
    )


def fetch_company_news(db, stock) -> int:
    return _fetch_source(db, stock, "investing_company", _finbert_score)
