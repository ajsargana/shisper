import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPKMixin


class EventLog(Base, UUIDPKMixin):
    """Audit/replay trail — every published_event call inserts one row here
    before fanning out to handlers."""

    __tablename__ = "event_log"

    event_type: Mapped[str] = mapped_column(String, nullable=False, index=True)
    aoi_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("aois.id"), nullable=True, index=True)
    payload: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    correlation_id: Mapped[uuid.UUID | None] = mapped_column(nullable=True)
