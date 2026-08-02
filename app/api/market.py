from __future__ import annotations
from typing import List
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import get_db
from app.services import market_overview as mo

router = APIRouter(prefix="/api/market", tags=["market"])


class SlotConfig(BaseModel):
    slot_position: int
    ticker:        str | None = None
    display_name:  str | None = None


@router.get("/slots")
def get_slots(db: Session = Depends(get_db)):
    return mo.get_slots(db)


@router.put("/slots")
def save_slots(slots: List[SlotConfig], db: Session = Depends(get_db)):
    mo.save_slots(db, [s.model_dump() for s in slots])
    return {"ok": True}


@router.get("/quote/{ticker}")
def get_quote(ticker: str):
    return mo.get_intraday(ticker.upper())


@router.get("/movers")
def get_movers():
    return mo.get_top_movers()


@router.get("/sectors")
def get_sectors():
    return mo.get_sector_performance()
