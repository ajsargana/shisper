import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import CheckConstraint, DateTime, Float, ForeignKey, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPKMixin

SCENE_STATUSES = ("discovered", "downloading", "downloaded", "pending_credentials", "failed", "processed")


class SatelliteScene(Base, UUIDPKMixin):
    __tablename__ = "satellite_scenes"
    __table_args__ = (CheckConstraint(f"status IN {SCENE_STATUSES}", name="ck_satellite_scenes_status"),)

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String, nullable=False)  # sentinel_stac | cdse | earthdata
    scene_id: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    acquired_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ingested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    cloud_cover: Mapped[float | None] = mapped_column(Float, nullable=True)
    footprint: Mapped[str] = mapped_column(Geometry(geometry_type="POLYGON", srid=4326), nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False, default="discovered")
    storage_path: Mapped[str | None] = mapped_column(String, nullable=True)
    metadata_: Mapped[dict] = mapped_column("metadata", JSONB, nullable=False, default=dict)
