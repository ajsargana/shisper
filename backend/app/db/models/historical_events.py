import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPKMixin

# NASA's Cooperative Open Online Landslide Repository (COOLR) hosts the real,
# citable Global Landslide Catalog -- media/citizen-report-derived, each
# record carrying its own disclosed `location_accuracy_km` (often 5-50km,
# geocoded to the nearest named place, not a surveyed point). Live-verified
# to cover this exact corridor: real KKH/Kohistan/Dasu landslide and rockfall
# reports with dates, triggers, and fatality counts exist in COOLR's
# "Reports" layer (curated "Events" layer had none in this bbox). This is a
# real historical inventory, not a fabricated one -- just coarser-resolution
# than a dedicated NDMA/NHA survey would be, which is why accuracy is stored
# per-record rather than assumed.


class HistoricalLandslideEvent(Base, UUIDPKMixin):
    __tablename__ = "historical_landslide_events"
    __table_args__ = (
        UniqueConstraint("source", "source_event_id", name="uq_historical_landslide_events_source_ref"),
    )

    corridor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("corridors.id"), nullable=False, index=True)
    nearest_segment_aoi_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("aois.id"), nullable=True, index=True)
    distance_to_nearest_segment_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String, nullable=False, default="nasa_glc_coolr")
    source_event_id: Mapped[str] = mapped_column(String, nullable=False)
    title: Mapped[str | None] = mapped_column(String, nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    location_description: Mapped[str | None] = mapped_column(String, nullable=True)
    location_accuracy_km: Mapped[float | None] = mapped_column(Float, nullable=True)
    category: Mapped[str | None] = mapped_column(String, nullable=True)
    trigger: Mapped[str | None] = mapped_column(String, nullable=True)
    size: Mapped[str | None] = mapped_column(String, nullable=True)
    setting: Mapped[str | None] = mapped_column(String, nullable=True)
    fatality_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    injury_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    event_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    geom: Mapped[str] = mapped_column(Geometry(geometry_type="POINT", srid=4326), nullable=False)
    source_link: Mapped[str | None] = mapped_column(String, nullable=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
