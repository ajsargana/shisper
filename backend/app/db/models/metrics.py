import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import DateTime, Float, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPKMixin


class LakeMetric(Base, UUIDPKMixin):
    __tablename__ = "lake_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    area_m2: Mapped[float] = mapped_column(Float, nullable=False)
    perimeter_m: Mapped[float] = mapped_column(Float, nullable=False)
    centroid: Mapped[str] = mapped_column(Geometry(geometry_type="POINT", srid=4326), nullable=False)
    volume_m3_estimate: Mapped[float | None] = mapped_column(Float, nullable=True)
    area_change_pct_7d: Mapped[float | None] = mapped_column(Float, nullable=True)
    area_change_pct_30d: Mapped[float | None] = mapped_column(Float, nullable=True)
    source_vector_feature_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("vector_features.id"), nullable=False)
    method: Mapped[str] = mapped_column(String, nullable=False)


class GlacierMetric(Base, UUIDPKMixin):
    __tablename__ = "glacier_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    area_m2: Mapped[float] = mapped_column(Float, nullable=False)
    terminus_position: Mapped[str | None] = mapped_column(Geometry(geometry_type="POINT", srid=4326), nullable=True)
    retreat_m_since_last: Mapped[float | None] = mapped_column(Float, nullable=True)
    method: Mapped[str] = mapped_column(String, nullable=False)


class SnowCoverMetric(Base, UUIDPKMixin):
    __tablename__ = "snow_cover_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    snow_area_m2: Mapped[float] = mapped_column(Float, nullable=False)
    snow_fraction_pct: Mapped[float] = mapped_column(Float, nullable=False)
    method: Mapped[str] = mapped_column(String, nullable=False)


class HydrologyMetric(Base, UUIDPKMixin):
    __tablename__ = "hydrology_metrics"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    dem_tile_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("dem_tiles.id"), nullable=False)
    mean_slope_deg: Mapped[float] = mapped_column(Float, nullable=False)
    max_slope_deg: Mapped[float] = mapped_column(Float, nullable=False)
    watershed_area_m2: Mapped[float] = mapped_column(Float, nullable=False)
    flow_accumulation_max: Mapped[float] = mapped_column(Float, nullable=False)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
