from sqlalchemy import String, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database import Base


class Stock(Base):
    __tablename__ = "stocks"

    id: Mapped[int] = mapped_column(primary_key=True)
    symbol: Mapped[str] = mapped_column(String(10), unique=True, nullable=False)
    company_name: Mapped[str | None] = mapped_column(String(255))
    sector: Mapped[str | None] = mapped_column(String(100))
    industry: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    prices: Mapped[list["StockPrice"]] = relationship(back_populates="stock", cascade="all, delete-orphan")
    indicators: Mapped[list["TechnicalIndicator"]] = relationship(back_populates="stock", cascade="all, delete-orphan")
    sentiment_records: Mapped[list["SentimentRecord"]] = relationship(back_populates="stock", cascade="all, delete-orphan")
    model_runs: Mapped[list["ModelRun"]] = relationship(back_populates="stock", cascade="all, delete-orphan")
    predictions: Mapped[list["Prediction"]] = relationship(back_populates="stock", cascade="all, delete-orphan")
    signals: Mapped[list["Signal"]] = relationship(back_populates="stock", cascade="all, delete-orphan")
    signal_outcomes: Mapped[list["SignalOutcome"]] = relationship(back_populates="stock", cascade="all, delete-orphan")
    fundamental: Mapped["Fundamental | None"] = relationship(back_populates="stock", cascade="all, delete-orphan", uselist=False)
    snapshots: Mapped[list["DailySnapshot"]] = relationship(back_populates="stock", cascade="all, delete-orphan")
