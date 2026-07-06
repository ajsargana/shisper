import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import DateTime, Float, ForeignKey, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPKMixin


class SeismicEvent(Base, UUIDPKMixin):
    """Global earthquake events from USGS — not AOI-scoped. Relevance to a
    particular AOI is computed separately in SeismicAOIRelevance."""

    __tablename__ = "seismic_events"

    source: Mapped[str] = mapped_column(String, nullable=False, default="usgs")
    usgs_id: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    magnitude: Mapped[float] = mapped_column(Float, nullable=False)
    depth_km: Mapped[float | None] = mapped_column(Float, nullable=True)
    location: Mapped[str] = mapped_column(Geometry(geometry_type="POINT", srid=4326), nullable=False)
    place: Mapped[str | None] = mapped_column(String, nullable=True)
    raw: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)


class SeismicAOIRelevance(Base, UUIDPKMixin):
    __tablename__ = "seismic_aoi_relevance"
    __table_args__ = (
        UniqueConstraint("seismic_event_id", "aoi_id", name="uq_seismic_aoi_relevance_event_aoi"),
    )

    seismic_event_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("seismic_events.id"), nullable=False, index=True)
    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    distance_km: Mapped[float] = mapped_column(Float, nullable=False)
