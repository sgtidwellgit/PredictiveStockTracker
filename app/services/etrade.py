"""
E*TRADE API integration via OAuth 1.0a.

Authorization is a two-step browser flow:
  1. GET /api/etrade/authorize  → returns the E*TRADE login URL
  2. User logs in, copies the verifier code shown by E*TRADE
  3. POST /api/etrade/verify { "code": "..." }  → exchanges for access token, saves to etrade_token.json
"""

import json
import logging
from pathlib import Path
from rauth import OAuth1Service
from app.config import settings

logger = logging.getLogger(__name__)

TOKEN_FILE = Path("etrade_token.json")
_REQUEST_TOKEN_STORE: dict = {}   # temp in-memory store between step 1 and step 2

BASE_URL = "https://apisb.etrade.com" if settings.etrade_sandbox else "https://api.etrade.com"
AUTH_URL = "https://us.etrade.com/e/t/etws/authorize"


def _service() -> OAuth1Service:
    return OAuth1Service(
        name="etrade",
        consumer_key=settings.etrade_consumer_key,
        consumer_secret=settings.etrade_consumer_secret,
        request_token_url=f"{BASE_URL}/oauth/request_token",
        access_token_url=f"{BASE_URL}/oauth/access_token",
        authorize_url=AUTH_URL,
        base_url=BASE_URL,
    )


def start_auth() -> str:
    """Step 1: get a request token and return the E*TRADE authorization URL."""
    service = _service()
    request_token, request_token_secret = service.get_request_token(
        params={"oauth_callback": "oob", "format": "json"}
    )
    _REQUEST_TOKEN_STORE["token"] = request_token
    _REQUEST_TOKEN_STORE["secret"] = request_token_secret
    return f"{AUTH_URL}?key={settings.etrade_consumer_key}&token={request_token}"


def complete_auth(verifier_code: str) -> None:
    """Step 2: exchange the verifier code for an access token and cache it."""
    if "token" not in _REQUEST_TOKEN_STORE:
        raise RuntimeError("No pending authorization. Call start_auth() first.")

    service = _service()
    session = service.get_auth_session(
        _REQUEST_TOKEN_STORE["token"],
        _REQUEST_TOKEN_STORE["secret"],
        params={"oauth_verifier": verifier_code.strip()},
    )
    TOKEN_FILE.write_text(json.dumps({
        "access_token": session.access_token,
        "access_token_secret": session.access_token_secret,
    }))
    _REQUEST_TOKEN_STORE.clear()


def _session():
    if not TOKEN_FILE.exists():
        raise RuntimeError("E*TRADE not authorized. Use the Authorize button in the Portfolio tab.")

    service = _service()
    token = json.loads(TOKEN_FILE.read_text())
    return service.get_session((token["access_token"], token["access_token_secret"]))


def get_quote(symbol: str) -> dict:
    try:
        session = _session()
        url = f"{BASE_URL}/v1/market/quote/{symbol.upper()}.json"
        resp = session.get(url, params={"detailFlag": "INTRADAY"})
        data = resp.json()
        quote_data = (
            data.get("QuoteResponse", {})
            .get("QuoteData", [{}])[0]
            .get("Intraday", {})
        )
        return {
            "symbol": symbol.upper(),
            "last": quote_data.get("lastTrade"),
            "bid": quote_data.get("bid"),
            "ask": quote_data.get("ask"),
            "volume": quote_data.get("totalVolume"),
            "change": quote_data.get("change"),
            "change_pct": quote_data.get("changePercent"),
        }
    except Exception as e:
        return {"symbol": symbol.upper(), "error": str(e)}


def get_portfolio() -> list[dict]:
    try:
        session = _session()

        accounts_resp = session.get(f"{BASE_URL}/v1/accounts/list.json")
        accounts = accounts_resp.json()

        account_list = (
            accounts.get("AccountListResponse", {})
            .get("Accounts", {})
            .get("Account", [])
        )
        # API sometimes returns a single dict instead of a list
        if isinstance(account_list, dict):
            account_list = [account_list]
        if not account_list:
            logger.warning("E*TRADE: no accounts found in response")
            return []

        account_id = account_list[0].get("accountIdKey") or account_list[0].get("accountId", "")
        port_resp = session.get(f"{BASE_URL}/v1/accounts/{account_id}/portfolio.json")
        port = port_resp.json()

        account_portfolio = (
            port.get("PortfolioResponse", {})
            .get("AccountPortfolio", [])
        )
        if isinstance(account_portfolio, dict):
            account_portfolio = [account_portfolio]
        if not account_portfolio:
            return []

        positions = account_portfolio[0].get("Position", [])
        if isinstance(positions, dict):
            positions = [positions]

        result = []
        for p in positions:
            product = p.get("Product") or {}
            quick   = p.get("Quick") or {}
            symbol  = product.get("symbol") or p.get("symbolDescription", "")
            result.append({
                "symbol":           symbol,
                "quantity":         p.get("quantity"),
                "price_paid":       p.get("pricePaid"),       # cost per share
                "cost_basis":       p.get("totalCost"),       # total cost
                "market_value":     p.get("marketValue"),
                "last_price":       quick.get("lastTrade"),
                "change_pct":       quick.get("changePct"),
                "gain_loss":        p.get("totalGain"),
                "gain_loss_pct":    p.get("totalGainPct"),
                "days_gain":        p.get("daysGain"),
                "days_gain_pct":    p.get("daysGainPct"),
                "pct_of_portfolio": p.get("pctOfPortfolio"),
            })
        return result
    except Exception as e:
        logger.exception("E*TRADE get_portfolio failed")
        return [{"error": str(e)}]
