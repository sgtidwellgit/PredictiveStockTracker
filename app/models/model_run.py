from sqlalchemy import ForeignKey, String, Integer, Numeric, Boolean, Text, DateTime, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database import Base


class ModelRun(Base):
    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    stock_id: Mapped[int] = mapped_column(ForeignKey("stocks.id", ondelete="CASCADE"), nullable=False)
    model_type: Mapped[str] = mapped_column(String(50), nullable=False)
    horizon: Mapped[str] = mapped_column(String(20), nullable=False)
    horizon_days: Mapped[int] = mapped_column(Integer, nullable=False)
    trained_at: Mapped[DateTime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    mae: Mapped[float | None] = mapped_column(Numeric(18, 6))
    rmse: Mapped[float | None] = mapped_column(Numeric(18, 6))
    r2: Mapped[float | None] = mapped_column(Numeric(12, 6))
    mape: Mapped[float | None] = mapped_column(Numeric(12, 4))
    hyperparameters: Mapped[dict | None] = mapped_column(JSONB)
    model_path: Mapped[str | None] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # Walk-forward validation results (out-of-sample, no look-ahead bias)
    wf_direction_accuracy: Mapped[float | None] = mapped_column(Numeric(5, 4))
    wf_mape:               Mapped[float | None] = mapped_column(Numeric(8, 3))
    wf_n_windows:          Mapped[int | None]   = mapped_column(Integer)
    # Regime context at training time — enables regime-specific weight boosting
    market_regime:         Mapped[str | None]   = mapped_column(String(30))
    # Full feature importance vector (XGBoost/LightGBM only)
    feature_importance_json: Mapped[dict | None] = mapped_column(JSONB)
    # Best hyperparameters found by Optuna (overrides model defaults when present)
    tune_params:           Mapped[dict | None]  = mapped_column(JSONB)

    stock: Mapped["Stock"] = relationship(back_populates="model_runs")
    predictions: Mapped[list["Prediction"]] = relationship(back_populates="model_run", cascade="all, delete-orphan")
