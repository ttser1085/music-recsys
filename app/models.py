from datetime import datetime, timezone
from sqlalchemy import JSON, DateTime, String
from sqlalchemy.orm import Mapped, mapped_column
from app.database import Base

class PredictionRecord(Base):
    __tablename__ = 'predictions'

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    model: Mapped[str] = mapped_column(String(32))
    history: Mapped[list[int]] = mapped_column(JSON)
    tracks: Mapped[list[int]] = mapped_column(JSON)
    fallback: Mapped[bool]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))