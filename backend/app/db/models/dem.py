import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import DateTime, Float, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPKMixin


class DEMTile(Base, UUIDPKMixin):
    __tablename__ = "dem_tiles"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String, nullable=False, default="copernicus_glo30")
    file_path: Mapped[str] = mapped_column(String, nullable=False)
    resolution_m: Mapped[float] = mapped_column(Float, nullable=False)
    bbox: Mapped[str] = mapped_column(Geometry(geometry_type="POLYGON", srid=4326), nullable=False)
    downloaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
