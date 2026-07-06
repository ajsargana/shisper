import uuid
from datetime import datetime

from geoalchemy2 import Geometry
from sqlalchemy import CheckConstraint, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, CreatedAtMixin, UUIDPKMixin

ANNOTATION_CATEGORIES = ("observation", "concern", "correction", "other")


class Annotation(Base, UUIDPKMixin, CreatedAtMixin):
    __tablename__ = "annotations"
    __table_args__ = (
        CheckConstraint(f"category IN {ANNOTATION_CATEGORIES}", name="ck_annotations_category"),
    )

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    user_email: Mapped[str] = mapped_column(String, nullable=False)
    geom: Mapped[str | None] = mapped_column(Geometry(geometry_type="GEOMETRY", srid=4326), nullable=True)
    note: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(String, nullable=False, default="observation")
    related_table: Mapped[str | None] = mapped_column(String, nullable=True)
    related_id: Mapped[uuid.UUID | None] = mapped_column(nullable=True)
