import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import BigInteger, DateTime, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPKMixin

WATERWAY_TYPES = ("river", "stream")


class RiverFeature(Base, UUIDPKMixin):
    """Real OSM river/stream geometry for a corridor -- kept separate from
    VectorFeature (which is aoi_id-scoped) since a river spans many segments
    at once; fetched once per corridor (like DEM/SoilGrids/land cover, not
    per-segment), queried by real distance from any segment's boundary."""

    __tablename__ = "river_features"
    __table_args__ = (UniqueConstraint("osm_way_id", name="uq_river_features_osm_way_id"),)

    corridor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("corridors.id"), nullable=False, index=True)
    # BigInteger, not Integer -- real modern OSM way IDs can exceed int32
    # (see infrastructure.py's InfrastructureObject.osm_id for the live case
    # that surfaced this).
    osm_way_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    waterway_type: Mapped[str] = mapped_column(String, nullable=False)
    name: Mapped[str | None] = mapped_column(String, nullable=True)
    geom: Mapped[str] = mapped_column(Geometry(geometry_type="LINESTRING", srid=4326), nullable=False)
    source: Mapped[str] = mapped_column(String, nullable=False, default="osm_overpass")
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
