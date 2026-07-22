import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import BigInteger, DateTime, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPKMixin

ROAD_HIGHWAY_CLASSES = ("trunk", "primary", "secondary", "tertiary", "unclassified")


class RoadFeature(Base, UUIDPKMixin):
    """Real OSM road geometry for a corridor -- fetched once per corridor
    (same pattern as RiverFeature/FaultTrace), queried by real distance from
    any segment or training-sample AOI's boundary. Road proximity is a
    disclosed-low-signal factor for corridor segments themselves (every
    segment is centered on the road it monitors, so this is near-constant
    there) -- it earns its keep for the regional training points used in
    offline weight calibration, where distance-to-road genuinely varies."""

    __tablename__ = "road_features"
    __table_args__ = (UniqueConstraint("osm_way_id", name="uq_road_features_osm_way_id"),)

    corridor_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("corridors.id"), nullable=False, index=True)
    # BigInteger, not Integer -- see RiverFeature.osm_way_id's comment; real
    # modern OSM way IDs can exceed int32.
    osm_way_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    highway_class: Mapped[str] = mapped_column(String, nullable=False)
    name: Mapped[str | None] = mapped_column(String, nullable=True)
    geom: Mapped[str] = mapped_column(Geometry(geometry_type="LINESTRING", srid=4326), nullable=False)
    source: Mapped[str] = mapped_column(String, nullable=False, default="osm_overpass")
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
