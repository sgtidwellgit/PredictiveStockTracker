from datetime import date, datetime
from sqlalchemy import String, Date, Numeric, DateTime, Integer, ForeignKey, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database import Base


class DailySnapshot(Base):
    __tablename__ = "daily_analysis_snapshot"
    __table_args__ = (
        UniqueConstraint("stock_id", "run_date", name="uq_snapshot_stock_date"),
    )

    id:       Mapped[int]  = mapped_column(primary_key=True)
    stock_id: Mapped[int]  = mapped_column(ForeignKey("stocks.id", ondelete="CASCADE"), nullable=False)
    symbol:   Mapped[str]  = mapped_column(String(20), nullable=False)
    run_date: Mapped[date] = mapped_column(Date, nullable=False)

    # Signal summary
    signal:       Mapped[str   | None] = mapped_column(String(30))
    score:        Mapped[float | None] = mapped_column(Numeric(6, 2))
    confidence:   Mapped[str   | None] = mapped_column(String(20))
    market_regime: Mapped[str  | None] = mapped_column(String(30))
    current_price: Mapped[float | None] = mapped_column(Numeric(12, 4))
    target_price:  Mapped[float | None] = mapped_column(Numeric(12, 4))
    pct_change:    Mapped[float | None] = mapped_column(Numeric(8, 4))
    stop_loss:     Mapped[float | None] = mapped_column(Numeric(12, 4))
    risk_reward:   Mapped[float | None] = mapped_column(Numeric(8, 4))

    # Data quality
    data_quality_score: Mapped[float | None] = mapped_column(Numeric(5, 3))

    # Four-dimension confidence
    model_confidence:       Mapped[float | None] = mapped_column(Numeric(5, 4))
    data_confidence:        Mapped[float | None] = mapped_column(Numeric(5, 4))
    signal_confidence:      Mapped[float | None] = mapped_column(Numeric(5, 4))
    trade_setup_confidence: Mapped[float | None] = mapped_column(Numeric(5, 4))

    # Component scores (flat for easy SQL aggregation)
    score_price_magnitude: Mapped[float | None] = mapped_column(Numeric(6, 2))
    score_model_agreement: Mapped[float | None] = mapped_column(Numeric(6, 2))
    score_sentiment:       Mapped[float | None] = mapped_column(Numeric(6, 2))
    score_technical:       Mapped[float | None] = mapped_column(Numeric(6, 2))
    score_fundamental:     Mapped[float | None] = mapped_column(Numeric(6, 2))
    score_macro:           Mapped[float | None] = mapped_column(Numeric(6, 2))
    score_insider:         Mapped[float | None] = mapped_column(Numeric(6, 2))
    score_market_intel:    Mapped[float | None] = mapped_column(Numeric(6, 2))

    # Sentiment aggregate
    sentiment_score: Mapped[float | None] = mapped_column(Numeric(8, 4))
    sentiment_label: Mapped[str   | None] = mapped_column(String(20))
    sentiment_count: Mapped[int   | None] = mapped_column(Integer)

    # Full predictions: {horizon: {model: {predicted_price, lower_bound, upper_bound, confidence, r2}}}
    model_predictions: Mapped[dict | None] = mapped_column(JSONB)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    stock: Mapped["Stock"] = relationship(back_populates="snapshots")
