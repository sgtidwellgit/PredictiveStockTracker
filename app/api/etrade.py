from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.config import settings

router = APIRouter(prefix="/api/etrade", tags=["etrade"])

_PLACEHOLDERS = {"your_consumer_key", "your_key_here", "", None}


def _check_configured():
    if settings.etrade_consumer_key in _PLACEHOLDERS:
        raise HTTPException(
            status_code=503,
            detail="E*TRADE Consumer Key not configured. Add ETRADE_CONSUMER_KEY and ETRADE_CONSUMER_SECRET to .env",
        )


def _is_configured() -> bool:
    return settings.etrade_consumer_key not in _PLACEHOLDERS


@router.get("/status")
def etrade_status():
    from pathlib import Path
    configured = _is_configured()
    authorized = Path("etrade_token.json").exists() and configured
    return {
        "configured": configured,
        "authorized": authorized,
        "sandbox": settings.etrade_sandbox,
        "message": (
            "Ready" if authorized
            else "Keys configured — click Authorize to log in" if configured
            else "Add ETRADE_CONSUMER_KEY to .env (developer.etrade.com)"
        ),
    }


@router.get("/authorize")
def authorize():
    """Step 1: returns the E*TRADE login URL for the user to visit."""
    _check_configured()
    from app.services.etrade import start_auth
    try:
        url = start_auth()
        return {"auth_url": url}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class VerifyRequest(BaseModel):
    code: str


@router.post("/verify")
def verify(req: VerifyRequest):
    """Step 2: exchange the verifier code E*TRADE showed the user for an access token."""
    _check_configured()
    from app.services.etrade import complete_auth
    try:
        complete_auth(req.code)
        return {"status": "authorized"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/quote/{symbol}")
def get_quote(symbol: str):
    _check_configured()
    from app.services.etrade import get_quote
    return get_quote(symbol.upper())


@router.get("/portfolio")
def get_portfolio():
    _check_configured()
    from app.services.etrade import get_portfolio
    positions = get_portfolio()
    if positions and "error" in positions[0]:
        err = positions[0]["error"]
        if "not authorized" in err.lower() or "token" in err.lower():
            raise HTTPException(status_code=401, detail="E*TRADE session expired. Re-authorize in the Portfolio tab.")
        raise HTTPException(status_code=500, detail=err)
    return positions
