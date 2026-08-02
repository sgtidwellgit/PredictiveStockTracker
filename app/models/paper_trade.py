from sqlalchemy import ForeignKey, Numeric, String, Boolean, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database import Base


class PaperTrade(Base):
    __tablename__ = "paper_trades"

    id:             Mapped[int]        = mapped_column(primary_key=True)
    signal_id:      Mapped[int|None]   = mapped_column(ForeignKey("signals.id", ondelete="SET NULL"))
    stock_id:       Mapped[int]        = mapped_column(ForeignKey("stocks.id", ondelete="CASCADE"), nullable=False)
    symbol:         Mapped[str]        = mapped_column(String(20), nullable=False)
    direction:      Mapped[str]        = mapped_column(String(4),  nullable=False)   # BUY | SELL
    opened_at:      Mapped[DateTime]   = mapped_column(DateTime(timezone=True), server_default=func.now())
    entry_price:    Mapped[float|None] = mapped_column(Numeric(12, 4))
    position_size:  Mapped[float|None] = mapped_column(Numeric(12, 2))   # dollars
    shares:         Mapped[float|None] = mapped_column(Numeric(12, 4))   # position_size / entry_price
    stop_loss:      Mapped[float|None] = mapped_column(Numeric(12, 4))
    target_price:   Mapped[float|None] = mapped_column(Numeric(12, 4))
    closed_at:      Mapped[DateTime|None] = mapped_column(DateTime(timezone=True))
    exit_price:     Mapped[float|None] = mapped_column(Numeric(12, 4))
    exit_reason:    Mapped[str|None]   = mapped_column(String(20))   # STOP_HIT|TARGET_HIT|EXPIRED|SIGNAL_REVERSED|MANUAL
    pnl_pct:        Mapped[float|None] = mapped_column(Numeric(8, 4))
    pnl_dollars:    Mapped[float|None] = mapped_column(Numeric(12, 2))
    is_open:        Mapped[bool]       = mapped_column(Boolean, default=True)
