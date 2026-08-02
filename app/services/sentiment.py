import math
import requests
import yfinance as yf
from app.services import investing_com as _ic
from app.services import fmp as _fmp
from datetime import datetime, timezone, timedelta
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sqlalchemy.orm import Session

from app.models.sentiment import SentimentRecord
from app.models.stock import Stock
from app.config import settings

_vader = SentimentIntensityAnalyzer()
_PLACEHOLDERS = {"your_reddit_client_id", "your_key_here", "", None}
_AV_PLACEHOLDERS = {"your_key_here", "", None}


def _score(text: str) -> tuple[float, float]:
    """FinBERT if loaded, VADER as fallback."""
    try:
        from app.services.finbert_sentiment import score as finbert_score, is_available
        if is_available():
            return finbert_score(text)
    except Exception:
        pass
    s = _vader.polarity_scores(text)
    return round(s["compound"], 4), round(abs(s["pos"] - s["neg"]), 4)


# ── Alpha Vantage News Sentiment ───────────────────────────────────────────────
# Already have this key — returns pre-scored financial news, no scraping needed.

def fetch_alphavantage_sentiment(db: Session, stock: Stock) -> int:
    if settings.alpha_vantage_api_key in _AV_PLACEHOLDERS:
        return 0

    url = (
        f"https://www.alphavantage.co/query"
        f"?function=NEWS_SENTIMENT"
        f"&tickers={stock.symbol}"
        f"&limit=50"
        f"&apikey={settings.alpha_vantage_api_key}"
    )
    try:
        resp = requests.get(url, timeout=15)
        data = resp.json()
    except Exception:
        return 0

    feed = data.get("feed", [])
    saved = 0
    for article in feed:
        # AV returns per-ticker sentiment scores inside each article
        ticker_sentiments = article.get("ticker_sentiment", [])
        av_score = None
        for ts in ticker_sentiments:
            if ts.get("ticker", "").upper() == stock.symbol.upper():
                try:
                    av_score = float(ts.get("ticker_sentiment_score", 0))
                except (TypeError, ValueError):
                    pass
                break

        headline = article.get("title", "")
        if not headline:
            continue

        # Use AV's own score if present, otherwise run FinBERT/VADER on the headline
        if av_score is not None:
            score = round(av_score, 4)
            magnitude = abs(av_score)
        else:
            score, magnitude = _score(headline)

        published = None
        raw_time = article.get("time_published", "")
        if raw_time:
            try:
                published = datetime.strptime(raw_time, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            except ValueError:
                pass

        db.add(SentimentRecord(
            stock_id=stock.id,
            source="alphavantage",
            sentiment_score=score,
            magnitude=magnitude,
            headline=headline[:500],
            url=article.get("url"),
            published_at=published,
        ))
        saved += 1

    if saved:
        db.commit()
    return saved


# ── StockTwits (free public API, trader bullish/bearish labels) ────────────────

def fetch_stocktwits_sentiment(db: Session, stock: Stock) -> int:
    url = f"https://api.stocktwits.com/api/2/streams/symbol/{stock.symbol}.json"
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "StockTracker/1.0"})
        if resp.status_code != 200:
            return 0
        data = resp.json()
    except Exception:
        return 0

    messages = data.get("messages", [])
    saved = 0
    for msg in messages:
        text = msg.get("body", "").strip()
        if not text:
            continue

        # StockTwits users self-label as Bullish or Bearish — treat as ground truth
        entities = msg.get("entities", {})
        sentiment_label = (entities.get("sentiment") or {}).get("basic")
        if sentiment_label == "Bullish":
            score, magnitude = 0.6, 0.6
        elif sentiment_label == "Bearish":
            score, magnitude = -0.6, 0.6
        else:
            score, magnitude = _score(text)

        created_raw = msg.get("created_at", "")
        published = None
        if created_raw:
            try:
                published = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
            except ValueError:
                pass

        db.add(SentimentRecord(
            stock_id=stock.id,
            source="stocktwits",
            sentiment_score=score,
            magnitude=magnitude,
            headline=text[:500],
            published_at=published,
        ))
        saved += 1

    if saved:
        db.commit()
    return saved


# ── yfinance News (free, zero config needed) ──────────────────────────────────

def fetch_yfinance_news(db: Session, stock: Stock) -> int:
    try:
        ticker = yf.Ticker(stock.symbol)
        news = ticker.news or []
    except Exception:
        return 0

    saved = 0
    for article in news:
        content = article.get("content", {})
        title = content.get("title") or article.get("title", "")
        summary = content.get("summary") or ""
        text = f"{title} {summary}".strip()
        if not text:
            continue

        score, magnitude = _score(text)

        pub_date = content.get("pubDate") or article.get("providerPublishTime")
        published = None
        if isinstance(pub_date, str):
            try:
                published = datetime.fromisoformat(pub_date.replace("Z", "+00:00"))
            except ValueError:
                pass
        elif isinstance(pub_date, (int, float)):
            published = datetime.fromtimestamp(pub_date, tz=timezone.utc)

        url = (content.get("canonicalUrl") or {}).get("url") or article.get("link", "")

        db.add(SentimentRecord(
            stock_id=stock.id,
            source="yfinance_news",
            sentiment_score=score,
            magnitude=magnitude,
            headline=title[:500],
            url=url,
            published_at=published,
        ))
        saved += 1

    if saved:
        db.commit()
    return saved


# ── Reddit public JSON (no API key needed) ────────────────────────────────────
# Reddit exposes public search JSON without OAuth — just needs a good User-Agent.

_REDDIT_HEADERS = {"User-Agent": "StockTracker/1.0 (personal stock analysis tool)"}
_REDDIT_SUBREDDITS = ["wallstreetbets", "stocks", "investing", "StockMarket"]


def fetch_reddit_sentiment(db: Session, stock: Stock, limit: int = 10) -> int:
    saved = 0
    for sub in _REDDIT_SUBREDDITS:
        try:
            url = (
                f"https://www.reddit.com/r/{sub}/search.json"
                f"?q={stock.symbol}&restrict_sr=1&sort=new&t=week&limit={limit}"
            )
            resp = requests.get(url, headers=_REDDIT_HEADERS, timeout=10)
            if resp.status_code != 200:
                continue
            posts = resp.json().get("data", {}).get("children", [])
            for post in posts:
                data = post.get("data", {})
                title = data.get("title", "")
                body  = data.get("selftext", "")
                text  = f"{title} {body}".strip()
                if not text:
                    continue
                score, magnitude = _score(text)
                created = data.get("created_utc")
                published = datetime.fromtimestamp(created, tz=timezone.utc) if created else None
                db.add(SentimentRecord(
                    stock_id=stock.id,
                    source=f"reddit/{sub}",
                    sentiment_score=score,
                    magnitude=magnitude,
                    headline=title[:500],
                    raw_text=text[:2000],
                    url=f"https://reddit.com{data.get('permalink', '')}",
                    published_at=published,
                ))
                saved += 1
        except Exception:
            continue

    if saved:
        db.commit()
    return saved


# ── Google Trends (search interest = retail attention proxy) ──────────────────

def fetch_google_trends_sentiment(db: Session, stock: Stock) -> int:
    try:
        from pytrends.request import TrendReq
        pytrends = TrendReq(hl="en-US", tz=300, timeout=(5, 15))
        pytrends.build_payload([stock.symbol], timeframe="now 7-d", geo="US")
        df = pytrends.interest_over_time()
        if df.empty or stock.symbol not in df.columns:
            return 0

        series = df[stock.symbol].dropna()
        if len(series) < 2:
            return 0

        # Rising interest → bullish proxy; falling → bearish
        recent   = series.iloc[-6:].mean()   # last 6 hours
        baseline = series.iloc[:-6].mean()   # prior period
        if baseline == 0:
            return 0

        change_pct = (recent - baseline) / baseline
        # Map to -1..1 (capped at ±50% change = full signal)
        score = max(-1.0, min(1.0, change_pct * 2))

        db.add(SentimentRecord(
            stock_id=stock.id,
            source="google_trends",
            sentiment_score=round(score, 4),
            magnitude=round(abs(score), 4),
            headline=f"Google search interest change: {change_pct*100:+.1f}%",
            published_at=datetime.now(tz=timezone.utc),
        ))
        db.commit()
        return 1
    except Exception:
        return 0


# ── CNN Fear & Greed Index (market-wide sentiment) ────────────────────────────

def fetch_fear_greed(db: Session, stock: Stock) -> int:
    """
    Market-wide fear/greed. Applies equally to all stocks but useful context.
    Score 0-100 → mapped to -1..1 (-1=extreme fear, +1=extreme greed).
    """
    try:
        url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200:
            return 0
        score_raw = resp.json().get("fear_and_greed", {}).get("score")
        if score_raw is None:
            return 0
        # Map 0-100 → -1 to +1
        score = round((float(score_raw) - 50) / 50, 4)
        db.add(SentimentRecord(
            stock_id=stock.id,
            source="fear_greed",
            sentiment_score=score,
            magnitude=round(abs(score), 4),
            headline=f"CNN Fear & Greed Index: {score_raw:.0f}/100",
            published_at=datetime.now(tz=timezone.utc),
        ))
        db.commit()
        return 1
    except Exception:
        return 0


# ── Put/Call Ratio (options market sentiment) ─────────────────────────────────

def fetch_put_call_sentiment(db: Session, stock: Stock) -> int:
    """
    High put/call ratio = bearish (more people buying puts).
    Low put/call ratio = bullish (more calls).
    Neutral is ~0.7 for equities.
    """
    try:
        ticker = yf.Ticker(stock.symbol)
        expirations = ticker.options
        if not expirations:
            return 0

        # Use nearest expiration
        chain = ticker.option_chain(expirations[0])
        put_volume  = chain.puts["volume"].sum()
        call_volume = chain.calls["volume"].sum()
        if call_volume == 0:
            return 0

        pc_ratio = put_volume / call_volume
        # Neutral ~0.7. Map: <0.5 very bullish (+1), >1.2 very bearish (-1)
        if pc_ratio < 0.5:
            score = 0.8
        elif pc_ratio < 0.7:
            score = 0.4
        elif pc_ratio < 0.9:
            score = 0.0
        elif pc_ratio < 1.2:
            score = -0.4
        else:
            score = -0.8

        db.add(SentimentRecord(
            stock_id=stock.id,
            source="put_call_ratio",
            sentiment_score=round(score, 4),
            magnitude=round(abs(score), 4),
            headline=f"Put/Call ratio: {pc_ratio:.2f} ({'bullish' if score > 0 else 'bearish' if score < 0 else 'neutral'})",
            published_at=datetime.now(tz=timezone.utc),
        ))
        db.commit()
        return 1
    except Exception:
        return 0


# ── NewsAPI ────────────────────────────────────────────────────────────────────

def fetch_news_sentiment(db: Session, stock: Stock, page_size: int = 20) -> int:
    if settings.news_api_key in _PLACEHOLDERS:
        return 0

    url = (
        f"https://newsapi.org/v2/everything"
        f"?q={stock.symbol}+stock&language=en&sortBy=publishedAt"
        f"&pageSize={page_size}&apiKey={settings.news_api_key}"
    )
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            return 0
    except Exception:
        return 0

    saved = 0
    for article in resp.json().get("articles", []):
        text = f"{article.get('title', '')} {article.get('description', '')}".strip()
        if not text:
            continue
        score, magnitude = _score(text)
        published = None
        if article.get("publishedAt"):
            try:
                published = datetime.fromisoformat(article["publishedAt"].replace("Z", "+00:00"))
            except ValueError:
                pass
        db.add(SentimentRecord(
            stock_id=stock.id,
            source="newsapi",
            sentiment_score=score,
            magnitude=magnitude,
            headline=(article.get("title") or "")[:500],
            url=article.get("url"),
            published_at=published,
        ))
        saved += 1

    if saved:
        db.commit()
    return saved


# ── MarketWatch RSS Feeds (free, no auth) ─────────────────────────────────────
# Four complementary feeds — deduplicated by GUID across all four.
# mw_topstories has descriptions; the others are headline-only.

_MW_FEEDS = [
    "https://feeds.content.dowjones.io/public/rss/mw_marketpulse",
    "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "https://feeds.content.dowjones.io/public/rss/mw_realtimeheadlines",
    "https://feeds.content.dowjones.io/public/rss/mw_bulletins",
]
_MW_CACHE: dict = {}   # keyed by feed URL → {items, ts}
_MW_TTL = 900          # re-fetch each feed at most every 15 minutes


def _fetch_mw_feed(url: str) -> list[dict]:
    """Fetch and parse one MarketWatch RSS feed, returning a list of item dicts."""
    import xml.etree.ElementTree as ET
    import time

    cached = _MW_CACHE.get(url, {})
    if time.time() - cached.get("ts", 0) < _MW_TTL and "items" in cached:
        return cached["items"]

    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "StockTracker/1.0"})
        if resp.status_code != 200:
            return []
        root  = ET.fromstring(resp.content)
        items = []
        for item in root.iter("item"):
            title = (item.findtext("title")       or "").strip()
            desc  = (item.findtext("description") or "").strip()
            guid  = (item.findtext("guid")        or "").strip()
            link  = (item.findtext("link")        or "").strip()
            pub   = (item.findtext("pubDate")     or "").strip()
            if title:
                items.append({"title": title, "desc": desc, "guid": guid,
                               "link": link, "pubDate": pub})
        _MW_CACHE[url] = {"items": items, "ts": time.time()}
        return items
    except Exception:
        return []


def fetch_marketwatch_sentiment(db: Session, stock: Stock) -> int:
    from email.utils import parsedate_to_datetime

    # Merge all four feeds, deduplicate by GUID then by title
    seen_guids:  set[str] = set()
    seen_titles: set[str] = set()
    all_items: list[dict] = []
    for url in _MW_FEEDS:
        for item in _fetch_mw_feed(url):
            g = item["guid"]
            t = item["title"].lower()
            if (g and g in seen_guids) or t in seen_titles:
                continue
            if g:
                seen_guids.add(g)
            seen_titles.add(t)
            all_items.append(item)

    sym     = stock.symbol.upper()
    company = (stock.company_name or "").split()[0] if stock.company_name else ""

    saved = 0
    for item in all_items:
        title = item["title"]
        desc  = item["desc"]

        # Filter: headline or description must mention the ticker or company
        haystack = (title + " " + desc).upper()
        if sym not in haystack and (not company or company.lower() not in haystack.lower()):
            continue

        # Score title+description when available, headline-only otherwise
        text = f"{title} {desc}".strip() if desc else title
        score, magnitude = _score(text)

        published = None
        if item["pubDate"]:
            try:
                published = parsedate_to_datetime(item["pubDate"]).astimezone(timezone.utc)
            except Exception:
                pass

        db.add(SentimentRecord(
            stock_id        = stock.id,
            source          = "marketwatch",
            sentiment_score = score,
            magnitude       = magnitude,
            headline        = title[:500],
            url             = item.get("link"),
            published_at    = published,
        ))
        saved += 1

    if saved:
        db.commit()
    return saved


# ── EDGAR 8-K Filings (SEC material event disclosures) ────────────────────────

def fetch_edgar_8k_sentiment(db: Session, stock: Stock) -> int:
    """
    Score recent 8-K filings using item-code priors blended with FinBERT/VADER
    on the item description text.  Source weight is high because 8-K filings are
    mandated disclosures of material events — not opinion or speculation.
    """
    try:
        from app.services.edgar import get_recent_8k_events
        events = get_recent_8k_events(stock.symbol, days=30)
    except Exception:
        return 0

    saved = 0
    for event in events:
        base   = event["base_sentiment"]
        desc   = event["description"]
        nlp_score, nlp_mag = _score(desc)
        # Base prior carries 70% weight; NLP on description adds 30%
        final_score = round(0.7 * base + 0.3 * nlp_score, 4)
        magnitude   = round(max(abs(base), abs(nlp_score)), 4)

        pub_date = None
        try:
            pub_date = datetime.fromisoformat(event["date"]).replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            pass

        db.add(SentimentRecord(
            stock_id        = stock.id,
            source          = "edgar_8k",
            sentiment_score = final_score,
            magnitude       = magnitude,
            headline        = f"SEC 8-K: {desc}"[:500],
            published_at    = pub_date,
        ))
        saved += 1

    if saved:
        db.commit()
    return saved


# ── Local LLM Analysis ───────────────────────────────────────────────────────
# Runs last — queries all headlines/posts already saved this session and scores
# them together in a single LLM call for richer contextual understanding.

def fetch_llm_sentiment(db: Session, stock: Stock) -> int:
    try:
        from app.services import llm_sentiment
        if not llm_sentiment.is_available():
            return 0
    except Exception:
        return 0

    # Gather recent text from all other sources already committed to DB
    cutoff = datetime.now(tz=timezone.utc) - timedelta(hours=48)
    records = (
        db.query(SentimentRecord)
        .filter(
            SentimentRecord.stock_id   == stock.id,
            SentimentRecord.source     != "llm_analysis",
            SentimentRecord.published_at >= cutoff,
        )
        .order_by(SentimentRecord.published_at.desc())
        .limit(20)
        .all()
    )

    texts = []
    for r in records:
        text = (r.raw_text or r.headline or "").strip()
        if text and len(text) > 10:
            texts.append(text)

    if not texts:
        return 0

    try:
        score_val, magnitude, reason = llm_sentiment.score_batch(texts, stock.symbol)
        llm_sentiment.unload()   # free VRAM before ML training phase

        if score_val == 0.0 and not reason:
            return 0

        db.add(SentimentRecord(
            stock_id        = stock.id,
            source          = "llm_analysis",
            sentiment_score = score_val,
            magnitude       = magnitude,
            headline        = (reason or f"LLM synthesis of {len(texts)} sources")[:500],
            published_at    = datetime.now(tz=timezone.utc),
        ))
        db.commit()
        return 1
    except Exception as e:
        logger.warning("fetch_llm_sentiment failed for %s: %s", stock.symbol, e)
        return 0


# ── Aggregate ──────────────────────────────────────────────────────────────────

def fetch_all_sentiment(db: Session, stock: Stock) -> dict:
    """Run all sentiment sources. Each is independent — one failure never blocks the others."""
    counts = {}
    for name, fn in [
        ("alphavantage",  fetch_alphavantage_sentiment),
        ("stocktwits",    fetch_stocktwits_sentiment),
        ("yfinance_news", fetch_yfinance_news),
        ("newsapi",       fetch_news_sentiment),
        ("reddit",        fetch_reddit_sentiment),
        ("google_trends", fetch_google_trends_sentiment),
        ("fear_greed",    fetch_fear_greed),
        ("put_call",      fetch_put_call_sentiment),
        ("edgar_8k",           fetch_edgar_8k_sentiment),
        ("marketwatch",        fetch_marketwatch_sentiment),
        ("investing_analyst",  _ic.fetch_analyst_ratings),
        ("investing_earnings", _ic.fetch_earnings),
        ("investing_transcripts", _ic.fetch_transcripts),
        ("investing_insider",  _ic.fetch_insider),
        ("investing_company",  _ic.fetch_company_news),
        ("fmp_analyst",        _fmp.fetch_fmp_grades_sentiment),
        ("fmp_social",         _fmp.fetch_fmp_social_sentiment),
        ("fmp_news",           _fmp.fetch_fmp_news_sentiment),
        ("llm_analysis",       fetch_llm_sentiment),   # always last — reads other sources from DB
    ]:
        try:
            counts[name] = fn(db, stock)
        except Exception:
            counts[name] = 0
    return counts


def get_aggregate_sentiment(db: Session, stock_id: int, days: int = 7) -> dict:
    cutoff = datetime.now(tz=timezone.utc) - timedelta(days=days)
    records = (
        db.query(SentimentRecord)
        .filter(
            SentimentRecord.stock_id == stock_id,
            SentimentRecord.published_at >= cutoff,
        )
        .all()
    )
    if not records:
        return {"score": 0.0, "count": 0, "label": "neutral", "by_source": {}}

    # Use learned weights if enough backtesting history exists, else hand-tuned defaults
    try:
        from app.services.sentiment_calibrator import get_weights as _get_learned_weights
        source_weights = _get_learned_weights(db)
    except Exception:
        from app.services.sentiment_calibrator import DEFAULT_WEIGHTS as source_weights

    weighted_sum = 0.0
    weight_total = 0.0
    by_source: dict[str, list] = {}
    now = datetime.now(tz=timezone.utc)

    for r in records:
        base_w = source_weights.get(r.source, 1.0)
        # Freshness decay: τ=3 days → 1-day-old article keeps 72%, 6-day-old keeps 13%
        if r.published_at:
            pub = r.published_at if r.published_at.tzinfo else r.published_at.replace(tzinfo=timezone.utc)
            age_days = max(0.0, (now - pub).total_seconds() / 86400.0)
        else:
            age_days = 3.5  # unknown age → half-weight
        freshness = math.exp(-age_days / 3.0)
        w = base_w * freshness
        weighted_sum += float(r.sentiment_score) * w
        weight_total += w
        by_source.setdefault(r.source, []).append(float(r.sentiment_score))

    avg = weighted_sum / weight_total if weight_total else 0.0
    label = "bullish" if avg > 0.05 else "bearish" if avg < -0.05 else "neutral"

    source_summary = {src: round(sum(v)/len(v), 3) for src, v in by_source.items()}

    return {
        "score": round(avg, 4),
        "count": len(records),
        "label": label,
        "by_source": source_summary,
    }
