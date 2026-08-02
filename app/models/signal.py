from sqlalchemy import ForeignKey, String, Numeric, Boolean, Date, DateTime, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database import Base


class Signal(Base):
    __tablename__ = "signals"

    id: Mapped[int] = mapped_column(primary_key=True)
    stock_id: Mapped[int] = mapped_column(ForeignKey("stocks.id", ondelete="CASCADE"), nullable=False)
    generated_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    horizon: Mapped[str] = mapped_column(String(20), nullable=False, default="short")

    # BUY / HOLD / SELL — or do-not-trade states:
    # INSUFFICIENT_DATA | TOO_VOLATILE | EARNINGS_RISK | LOW_MODEL_AGREEMENT | STALE_DATA | CONFLICTING_SIGNALS
    signal: Mapped[str] = mapped_column(String(30), nullable=False)
    score: Mapped[float | None] = mapped_column(Numeric(5, 1))
    market_regime: Mapped[str | None] = mapped_column(String(30))

    current_price: Mapped[float | None] = mapped_column(Numeric(12, 4))
    entry_low: Mapped[float | None] = mapped_column(Numeric(12, 4))
    entry_high: Mapped[float | None] = mapped_column(Numeric(12, 4))
    target_price: Mapped[float | None] = mapped_column(Numeric(12, 4))
    stop_loss: Mapped[float | None] = mapped_column(Numeric(12, 4))
    risk_reward: Mapped[float | None] = mapped_column(Numeric(6, 2))

    # Legacy rolled-up label (High / Medium / Low) — derived from the four below
    confidence: Mapped[str] = mapped_column(String(10), nullable=False, default="Low")

    # Four-dimension confidence (0.0–1.0 each)
    model_confidence: Mapped[float | None] = mapped_column(Numeric(5, 4))
    data_confidence: Mapped[float | None] = mapped_column(Numeric(5, 4))
    signal_confidence: Mapped[float | None] = mapped_column(Numeric(5, 4))
    trade_setup_confidence: Mapped[float | None] = mapped_column(Numeric(5, 4))

    # Data quality
    data_quality_score: Mapped[float | None] = mapped_column(Numeric(5, 3))
    data_quality_flags: Mapped[list | None] = mapped_column(JSONB)

    timing: Mapped[str] = mapped_column(String(80), nullable=False, default="Monitor")
    component_scores: Mapped[dict | None] = mapped_column(JSONB)
    earnings_warning: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    next_earnings_date: Mapped[Date | None] = mapped_column(Date)
    target_date: Mapped[Date | None] = mapped_column(Date)

    stock: Mapped["Stock"] = relationship(back_populates="signals")
    outcomes: Mapped[list["SignalOutcome"]] = relationship(
        "SignalOutcome",
        primaryjoin="Signal.id == foreign(SignalOutcome.signal_id)",
        cascade="all, delete-orphan",
        viewonly=False,
    )
