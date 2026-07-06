import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPKMixin

RASTER_PRODUCT_TYPES = (
    "cloud_mask", "ndwi", "ndsi", "ndvi", "water_mask", "snow_mask", "change_mask",
    "dem_slope", "dem_aspect", "dem_flow_accum", "dem_flow_direction", "dem_hillshade",
)


class RasterProduct(Base, UUIDPKMixin):
    __tablename__ = "raster_products"
    __table_args__ = (
        CheckConstraint(f"product_type IN {RASTER_PRODUCT_TYPES}", name="ck_raster_products_type"),
    )

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    scene_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("satellite_scenes.id"), nullable=True)
    dem_tile_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("dem_tiles.id"), nullable=True)
    product_type: Mapped[str] = mapped_column(String, nullable=False)
    file_path: Mapped[str] = mapped_column(String, nullable=False)
    crs: Mapped[str] = mapped_column(String, nullable=False)
    resolution_m: Mapped[float] = mapped_column(Float, nullable=False)
    produced_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    plugin_name: Mapped[str] = mapped_column(String, nullable=False)
    plugin_version: Mapped[str] = mapped_column(String, nullable=False)
    bbox: Mapped[str] = mapped_column(Geometry(geometry_type="POLYGON", srid=4326), nullable=False)
    metadata_: Mapped[dict] = mapped_column("metadata", JSONB, nullable=False, default=dict)
