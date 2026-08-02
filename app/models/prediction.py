from sqlalchemy import ForeignKey, Date, Numeric, Boolean, DateTime, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database import Base


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    model_run_id: Mapped[int] = mapped_column(ForeignKey("model_runs.id", ondelete="CASCADE"), nullable=False)
    stock_id: Mapped[int] = mapped_column(ForeignKey("stocks.id", ondelete="CASCADE"), nullable=False)
    predicted_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    target_date: Mapped[Date] = mapped_column(Date, nullable=False)
    predicted_price: Mapped[float] = mapped_column(Numeric(12, 4), nullable=False)
    lower_bound: Mapped[float | None] = mapped_column(Numeric(12, 4))
    upper_bound: Mapped[float | None] = mapped_column(Numeric(12, 4))
    confidence: Mapped[float | None] = mapped_column(Numeric(5, 4))
    actual_price: Mapped[float | None] = mapped_column(Numeric(12, 4))
    actual_in_bounds: Mapped[bool | None] = mapped_column(Boolean)
    features_snapshot: Mapped[dict | None] = mapped_column(JSONB)

    model_run: Mapped["ModelRun"] = relationship(back_populates="predictions")
    stock: Mapped["Stock"] = relationship(back_populates="predictions")
