from sqlalchemy import ForeignKey, Date, Numeric, BigInteger, DateTime, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database import Base


class TechnicalIndicator(Base):
    __tablename__ = "technical_indicators"
    __table_args__ = (UniqueConstraint("stock_id", "indicator_date"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    stock_id: Mapped[int] = mapped_column(ForeignKey("stocks.id", ondelete="CASCADE"), nullable=False)
    indicator_date: Mapped[Date] = mapped_column(Date, nullable=False)
    sma_20: Mapped[float | None] = mapped_column(Numeric(12, 4))
    sma_50: Mapped[float | None] = mapped_column(Numeric(12, 4))
    sma_200: Mapped[float | None] = mapped_column(Numeric(12, 4))
    ema_12: Mapped[float | None] = mapped_column(Numeric(12, 4))
    ema_26: Mapped[float | None] = mapped_column(Numeric(12, 4))
    macd: Mapped[float | None] = mapped_column(Numeric(12, 6))
    macd_signal: Mapped[float | None] = mapped_column(Numeric(12, 6))
    macd_hist: Mapped[float | None] = mapped_column(Numeric(12, 6))
    rsi_14: Mapped[float | None] = mapped_column(Numeric(6, 3))
    bb_upper: Mapped[float | None] = mapped_column(Numeric(12, 4))
    bb_mid: Mapped[float | None] = mapped_column(Numeric(12, 4))
    bb_lower: Mapped[float | None] = mapped_column(Numeric(12, 4))
    atr_14: Mapped[float | None] = mapped_column(Numeric(12, 4))
    volume_sma_20: Mapped[int | None] = mapped_column(BigInteger)
    created_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    stock: Mapped["Stock"] = relationship(back_populates="indicators")
