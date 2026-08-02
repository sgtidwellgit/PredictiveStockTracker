"""
SEC EDGAR client — Form 4 insider transactions and 8-K material event filings.

Uses the public EDGAR REST API (no API key required).
SEC requires a descriptive User-Agent: https://www.sec.gov/os/accessing-edgar-data
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta

import requests

_HEADERS = {
    "User-Agent": "StockTracker sgtidwell@x3316.com",
    "Accept-Encoding": "gzip, deflate",
}
_DATA_SEC   = "https://data.sec.gov"
_ARCHIVES   = "https://www.sec.gov/Archives/edgar/data"
_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

# ── Module-level caches ───────────────────────────────────────────────────────

_tickers_json: dict | None = None
_tickers_ts:   datetime | None = None
_TICKERS_TTL   = 86_400       # 24 h — SEC ticker list rarely changes

_cik_cache: dict[str, int] = {}

_insider_cache: dict[str, tuple[datetime, dict]] = {}
_eightk_cache:  dict[str, tuple[datetime, list]] = {}
_DATA_TTL = 4 * 3_600         # 4 h


# ── Ticker → CIK lookup ───────────────────────────────────────────────────────

def _get_all_tickers() -> dict:
    global _tickers_json, _tickers_ts
    now = datetime.utcnow()
    if _tickers_json is not None and _tickers_ts is not None:
        if (now - _tickers_ts).total_seconds() < _TICKERS_TTL:
            return _tickers_json
    try:
        resp = requests.get(_TICKERS_URL, headers=_HEADERS, timeout=15)
        resp.raise_for_status()
        _tickers_json = resp.json()
        _tickers_ts   = now
    except Exception:
        pass
    return _tickers_json or {}


def get_cik(ticker: str) -> int | None:
    """Return the 10-digit SEC CIK for a ticker, or None if not found."""
    ticker = ticker.upper()
    if ticker in _cik_cache:
        return _cik_cache[ticker]
    try:
        for entry in _get_all_tickers().values():
            if entry.get("ticker", "").upper() == ticker:
                cik = int(entry["cik_str"])
                _cik_cache[ticker] = cik
                return cik
    except Exception:
        pass
    return None


# ── Submissions helper ────────────────────────────────────────────────────────

def _get_recent_filings(cik: int, form_type: str, days: int) -> list[dict]:
    """
    Return filings of `form_type` in the last `days` days for this CIK.
    EDGAR submissions are newest-first; we stop scanning once we pass the cutoff.
    Each item: {date, accessionNumber, primaryDocument, items}
    """
    url = f"{_DATA_SEC}/submissions/CIK{cik:010d}.json"
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=10)
        resp.raise_for_status()
        recent = resp.json().get("filings", {}).get("recent", {})
    except Exception:
        return []

    forms      = recent.get("form", [])
    dates      = recent.get("filingDate", [])
    accessions = recent.get("accessionNumber", [])
    primaries  = recent.get("primaryDocument", [])
    items_list = recent.get("items", [])

    cutoff  = date.today() - timedelta(days=days)
    results = []
    for i, f in enumerate(forms):
        try:
            filing_date = date.fromisoformat(dates[i])
        except (ValueError, IndexError):
            continue
        if filing_date < cutoff:
            break   # newest-first — safe to stop
        if f == form_type:
            results.append({
                "date":            filing_date,
                "accessionNumber": accessions[i] if i < len(accessions) else "",
                "primaryDocument": primaries[i]  if i < len(primaries)  else "",
                "items":           items_list[i] if i < len(items_list) else "",
            })
    return results


# ── Form 4 parsing ────────────────────────────────────────────────────────────

def _fetch_filing_doc(cik: int, accession_no: str, primary_doc: str) -> str:
    acc_nodash = accession_no.replace("-", "")
    url = f"{_ARCHIVES}/{cik}/{acc_nodash}/{primary_doc}"
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=10)
        resp.raise_for_status()
        return resp.text
    except Exception:
        return ""


def _parse_form4(xml_text: str) -> tuple[int, int, float, float]:
    """
    Parse Form 4 XML.  Returns (buy_count, sell_count, buy_value, sell_value).
    Only open-market purchases (transaction code P) and sales (code S) are
    counted — awards, option exercises, and gifts are excluded because they
    do not reflect discretionary conviction.
    """
    if not xml_text:
        return 0, 0, 0.0, 0.0
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return 0, 0, 0.0, 0.0

    buy_count = sell_count = 0
    buy_value = sell_value = 0.0

    for txn in root.findall(".//nonDerivativeTransaction"):
        code_el   = txn.find(".//transactionCode")
        shares_el = txn.find(".//transactionShares/value")
        price_el  = txn.find(".//transactionPricePerShare/value")

        if code_el is None:
            continue
        code = (code_el.text or "").strip()
        if code not in ("P", "S"):
            continue

        try:
            shares = float(shares_el.text) if shares_el is not None and shares_el.text else 0.0
            price  = float(price_el.text)  if price_el  is not None and price_el.text  else 0.0
        except (ValueError, TypeError):
            shares = price = 0.0

        value = shares * price
        if code == "P":
            buy_count += 1
            buy_value += value
        else:
            sell_count += 1
            sell_value += value

    return buy_count, sell_count, buy_value, sell_value


def get_insider_summary(ticker: str, days: int = 60) -> dict:
    """
    Returns insider transaction summary for the last `days` days.

    Keys:
      buy_count   — open-market purchase transactions
      sell_count  — open-market sale transactions
      buy_value   — total USD value of purchases
      sell_value  — total USD value of sales
      net_ratio   — (buys - sells) / (buys + sells), range -1..1
      filing_count — number of Form 4 filings in window
    """
    cached = _insider_cache.get(ticker)
    if cached:
        ts, data = cached
        if (datetime.utcnow() - ts).total_seconds() < _DATA_TTL:
            return data

    result: dict = {
        "buy_count": 0, "sell_count": 0,
        "buy_value": 0.0, "sell_value": 0.0,
        "net_ratio": 0.0, "filing_count": 0,
    }

    cik = get_cik(ticker)
    if cik is None:
        _insider_cache[ticker] = (datetime.utcnow(), result)
        return result

    filings = _get_recent_filings(cik, "4", days)
    result["filing_count"] = len(filings)

    for filing in filings[:20]:   # cap HTTP calls at 20 filings
        xml_text = _fetch_filing_doc(cik, filing["accessionNumber"], filing["primaryDocument"])
        bc, sc, bv, sv = _parse_form4(xml_text)
        result["buy_count"]  += bc
        result["sell_count"] += sc
        result["buy_value"]  += bv
        result["sell_value"] += sv

    total = result["buy_count"] + result["sell_count"]
    if total > 0:
        result["net_ratio"] = round(
            (result["buy_count"] - result["sell_count"]) / total, 4
        )

    _insider_cache[ticker] = (datetime.utcnow(), result)
    return result


# ── 8-K event scoring ─────────────────────────────────────────────────────────

# Base sentiment for each SEC 8-K item code.
# Scores are directional priors; FinBERT/VADER is applied on top for 8-Ks with
# actionable text (e.g., earnings releases filed under item 2.02).
_8K_BASE_SENTIMENT: dict[str, float] = {
    "1.01":  0.15,   # entry into material agreement
    "1.02": -0.20,   # termination of agreement
    "1.03": -0.80,   # bankruptcy / receivership
    "2.01":  0.20,   # completed acquisition
    "2.02":  0.00,   # earnings release — direction unknown without reading text
    "2.03": -0.10,   # new debt obligation
    "2.04": -0.30,   # accelerated obligation
    "2.05": -0.25,   # exit / disposal costs
    "2.06": -0.50,   # material impairment
    "3.01": -0.70,   # delisting warning
    "4.01": -0.20,   # auditor change
    "4.02": -0.75,   # non-reliance / restatement
    "5.01":  0.10,   # change of control (takeover premium possible)
    "5.02": -0.15,   # director / officer departure
    "7.01":  0.00,   # Reg FD disclosure
    "8.01":  0.00,   # other events
    "9.01":  0.00,   # exhibits
}


def get_recent_8k_events(ticker: str, days: int = 30) -> list[dict]:
    """
    Returns recent 8-K events as a list of dicts.
    Each dict: {date, items (list[str]), base_sentiment, description}
    Results are cached for 4 hours.
    """
    cached = _eightk_cache.get(ticker)
    if cached:
        ts, data = cached
        if (datetime.utcnow() - ts).total_seconds() < _DATA_TTL:
            return data

    cik = get_cik(ticker)
    if cik is None:
        _eightk_cache[ticker] = (datetime.utcnow(), [])
        return []

    filings = _get_recent_filings(cik, "8-K", days)
    events: list[dict] = []
    for f in filings:
        item_codes = [c.strip() for c in f["items"].split(",") if c.strip()]
        sentiments = [_8K_BASE_SENTIMENT.get(c, 0.0) for c in item_codes]
        base_sentiment = sum(sentiments) / len(sentiments) if sentiments else 0.0
        events.append({
            "date":           str(f["date"]),
            "items":          item_codes,
            "base_sentiment": round(base_sentiment, 4),
            "description":    ", ".join(f"Item {c}" for c in item_codes),
        })

    _eightk_cache[ticker] = (datetime.utcnow(), events)
    return events
