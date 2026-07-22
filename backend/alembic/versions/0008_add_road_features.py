"""add road_features table

Revision ID: 0008
Revises: 0007
Create Date: 2026-07-11

Hand-written -- see 0002's docstring for why (postgis image's tiger_geocoder
tables confuse autogenerate). Geometry column follows the same pattern as
river_features/fault_traces (created via Base.metadata.create_all in 0001,
same geoalchemy2.Geometry type, hand-replicated here since this table postdates
the baseline migration).
"""
from typing import Sequence, Union

import geoalchemy2
import sqlalchemy as sa
from alembic import op

revision: str = "0008"
down_revision: Union[str, None] = "0007"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "road_features",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("corridor_id", sa.Uuid(), nullable=False),
        sa.Column("osm_way_id", sa.BigInteger(), nullable=False),
        sa.Column("highway_class", sa.String(), nullable=False),
        sa.Column("name", sa.String(), nullable=True),
        sa.Column(
            "geom",
            geoalchemy2.Geometry(geometry_type="LINESTRING", srid=4326),
            nullable=False,
        ),
        sa.Column("source", sa.String(), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["corridor_id"], ["corridors.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("osm_way_id", name="uq_road_features_osm_way_id"),
    )
    op.create_index(op.f("ix_road_features_corridor_id"), "road_features", ["corridor_id"])


def downgrade() -> None:
    op.drop_index(op.f("ix_road_features_corridor_id"), table_name="road_features")
    op.drop_table("road_features")
