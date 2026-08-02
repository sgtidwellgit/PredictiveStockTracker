from datetime import date, datetime
from sqlalchemy import ForeignKey, String, Numeric, Boolean, Date, DateTime, Integer, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database import Base


class SignalOutcome(Base):
    __tablename__ = "signal_outcomes"

    id: Mapped[int] = mapped_column(primary_key=True)
    signal_id: Mapped[int] = mapped_column(ForeignKey("signals.id", ondelete="CASCADE"), nullable=False)
    stock_id: Mapped[int] = mapped_column(ForeignKey("stocks.id", ondelete="CASCADE"), nullable=False)
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    horizon_days: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    signal_value: Mapped[str] = mapped_column(String(30), nullable=False)
    score: Mapped[float | None] = mapped_column(Numeric(5, 1))
    entry_price: Mapped[float] = mapped_column(Numeric(12, 4), nullable=False)
    target_price: Mapped[float | None] = mapped_column(Numeric(12, 4))
    stop_loss: Mapped[float | None] = mapped_column(Numeric(12, 4))
    actual_price_at_horizon: Mapped[float | None] = mapped_column(Numeric(12, 4))
    hit_target: Mapped[bool | None] = mapped_column(Boolean)
    hit_stop: Mapped[bool | None] = mapped_column(Boolean)
    return_pct: Mapped[float | None] = mapped_column(Numeric(8, 4))
    actual_in_bounds: Mapped[bool | None] = mapped_column(Boolean)
    target_date: Mapped[date | None] = mapped_column(Date)
    scored_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    stock: Mapped["Stock"] = relationship(back_populates="signal_outcomes")
