import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import BigInteger, CheckConstraint, DateTime, Float, ForeignKey, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPKMixin

INFRASTRUCTURE_OBJECT_TYPES = (
    "bridge", "tunnel", "hospital", "school", "power_tower", "power_line",
    "settlement", "building", "other_amenity",
)


class InfrastructureObject(Base, UUIDPKMixin):
    """Real OSM-sourced infrastructure along a corridor -- roads/bridges/
    tunnels/villages/buildings/power/hospitals/schools. Corridor-scoped (like
    RiverFeature), not AOI-scoped, since infrastructure is fetched once per
    corridor bbox and then linked to whichever segment contains/is nearest
    to it, not re-fetched per segment.

    Deliberately does NOT include status/risk_level/last_inspected_at/
    nearest_landslide_distance_m columns yet -- those need real inspection
    records, the eventual hazard engine, and a real historical-landslide
    inventory respectively (M7/M8), none of which exist yet. Adding those
    columns now would mean populating them with fabricated values, which
    this project must not do -- they're deferred, not silently skipped."""

    __tablename__ = "infrastructure_objects"
    __table_args__ = (
        UniqueConstraint("osm_type", "osm_id", name="uq_infrastructure_objects_osm_ref"),
        CheckConstraint(f"object_type IN {INFRASTRUCTURE_OBJECT_TYPES}", name="ck_infrastructure_objects_type"),
    )

    corridor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("corridors.id"), nullable=False, index=True)
    nearest_segment_aoi_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("aois.id"), nullable=True, index=True)
    distance_to_nearest_segment_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    osm_type: Mapped[str] = mapped_column(String, nullable=False)  # node | way
    # Plain Integer overflows for real modern OSM node IDs (verified live:
    # a real node in this corridor is 2572026097, past int32's ~2.15B max).
    osm_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    object_type: Mapped[str] = mapped_column(String, nullable=False)
    name: Mapped[str | None] = mapped_column(String, nullable=True)
    geom: Mapped[str] = mapped_column(Geometry(geometry_type="GEOMETRY", srid=4326), nullable=False)
    tags: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    source: Mapped[str] = mapped_column(String, nullable=False, default="osm_overpass")
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
