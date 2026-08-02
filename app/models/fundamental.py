from sqlalchemy import ForeignKey, Numeric, BigInteger, Date, DateTime, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database import Base


class Fundamental(Base):
    __tablename__ = "fundamentals"

    id: Mapped[int] = mapped_column(primary_key=True)
    stock_id: Mapped[int] = mapped_column(ForeignKey("stocks.id", ondelete="CASCADE"), nullable=False, unique=True)
    fetched_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    pe_ratio: Mapped[float | None] = mapped_column(Numeric(10, 2))
    forward_pe: Mapped[float | None] = mapped_column(Numeric(10, 2))
    eps: Mapped[float | None] = mapped_column(Numeric(10, 4))
    eps_growth: Mapped[float | None] = mapped_column(Numeric(8, 4))
    revenue_growth: Mapped[float | None] = mapped_column(Numeric(8, 4))
    profit_margin: Mapped[float | None] = mapped_column(Numeric(8, 4))
    debt_to_equity: Mapped[float | None] = mapped_column(Numeric(10, 4))
    market_cap: Mapped[int | None] = mapped_column(BigInteger)
    dividend_yield: Mapped[float | None] = mapped_column(Numeric(6, 4))
    next_earnings_date: Mapped[Date | None] = mapped_column(Date)
    raw_data: Mapped[dict | None] = mapped_column(JSONB)

    stock: Mapped["Stock"] = relationship(back_populates="fundamental")
