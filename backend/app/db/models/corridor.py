import uuid

from geoalchemy2 import Geometry
from sqlalchemy import Boolean, Float, ForeignKey, Integer, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, CreatedAtMixin, UUIDPKMixin


class Corridor(Base, UUIDPKMixin, CreatedAtMixin):
    """A linear highway corridor made of many CorridorSegments — the
    Thakot-Dasu KKH corridor is the first configured instance, not a special
    case in code. Mirrors AOI's onboarding pattern (config_snapshot +
    config_version) but for a corridor-level config (start/end place names,
    segmentation parameters) rather than a single lake config."""

    __tablename__ = "corridors"

    code: Mapped[str] = mapped_column(String, unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    start_place_name: Mapped[str] = mapped_column(String, nullable=False)
    end_place_name: Mapped[str] = mapped_column(String, nullable=False)
    total_length_km: Mapped[float | None] = mapped_column(Float, nullable=True)
    segment_length_km: Mapped[float] = mapped_column(Float, nullable=False)
    source_metadata: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    config_snapshot: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    config_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)


class CorridorSegment(Base, UUIDPKMixin, CreatedAtMixin):
    """One ~1km chainage-referenced slice of a Corridor. Backed 1:1 by its own
    `aois` row (aoi_id) so every existing aoi_id-keyed table/plugin/event
    (DEMTile, RasterProduct, RiskAssessment, the event bus, ...) works against
    a segment with zero modification — the segment's `AOI.boundary` is the
    buffered polygon around this segment's centerline slice."""

    __tablename__ = "corridor_segments"

    corridor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("corridors.id"), nullable=False, index=True)
    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, unique=True, index=True)
    segment_index: Mapped[int] = mapped_column(Integer, nullable=False)
    code: Mapped[str] = mapped_column(String, unique=True, nullable=False, index=True)
    chainage_start_km: Mapped[float] = mapped_column(Float, nullable=False)
    chainage_end_km: Mapped[float] = mapped_column(Float, nullable=False)
    centerline: Mapped[str] = mapped_column(Geometry(geometry_type="LINESTRING", srid=4326), nullable=False)
