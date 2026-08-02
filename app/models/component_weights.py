from datetime import datetime
from sqlalchemy import func, JSON, DateTime, Integer
from sqlalchemy.orm import Mapped, mapped_column
from app.database import Base


class ComponentWeights(Base):
    __tablename__ = "component_weights"

    id: Mapped[int] = mapped_column(primary_key=True)
    weights: Mapped[dict] = mapped_column(JSON, nullable=False)
    n_samples: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
