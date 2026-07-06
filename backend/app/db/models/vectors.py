import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, CreatedAtMixin, UUIDPKMixin

VECTOR_FEATURE_TYPES = (
    "lake_extent", "glacier_boundary", "watershed_boundary", "stream_network",
    "moraine_dam", "hazard_zone", "monitoring_station",
)


class VectorFeature(Base, UUIDPKMixin, CreatedAtMixin):
    __tablename__ = "vector_features"
    __table_args__ = (
        CheckConstraint(f"feature_type IN {VECTOR_FEATURE_TYPES}", name="ck_vector_features_type"),
    )

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    feature_type: Mapped[str] = mapped_column(String, nullable=False)
    geom: Mapped[str] = mapped_column(Geometry(geometry_type="GEOMETRY", srid=4326), nullable=False)
    valid_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    source_raster_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("raster_products.id"), nullable=True)
    area_m2: Mapped[float | None] = mapped_column(Float, nullable=True)
    perimeter_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    attributes: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    plugin_name: Mapped[str] = mapped_column(String, nullable=False)
    plugin_version: Mapped[str] = mapped_column(String, nullable=False)
