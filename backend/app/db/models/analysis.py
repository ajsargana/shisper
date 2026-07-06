import uuid
from datetime import datetime

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPKMixin


class AnalysisRun(Base, UUIDPKMixin):
    """Provenance ledger — one row per plugin execution, real or stub."""

    __tablename__ = "analysis_runs"
    __table_args__ = (
        CheckConstraint("status IN ('implemented', 'stub')", name="ck_analysis_runs_status"),
    )

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    plugin_name: Mapped[str] = mapped_column(String, nullable=False, index=True)
    plugin_version: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False)
    triggering_event_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("event_log.id"), nullable=True)
    input_refs: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    output_refs: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    success: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_summary: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
