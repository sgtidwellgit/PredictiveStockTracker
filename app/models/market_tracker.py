from sqlalchemy import Integer, String, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column
from app.database import Base


class MarketTrackerSlot(Base):
    __tablename__ = "market_tracker_slots"

    id:            Mapped[int]      = mapped_column(primary_key=True)
    slot_position: Mapped[int]      = mapped_column(Integer, nullable=False, unique=True)
    ticker:        Mapped[str|None] = mapped_column(String(20))
    display_name:  Mapped[str|None] = mapped_column(String(50))
    updated_at:    Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now())
