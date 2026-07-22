"""add susceptibility_hotspot_polygons table

Revision ID: 0012
Revises: 0011
Create Date: 2026-07-19

Hand-written -- see 0002's docstring for why (postgis image's tiger_geocoder
tables confuse autogenerate). Stores the actual vectorized footprint of each
above-threshold patch within a segment's per-pixel susceptibility raster
(plugins.susceptibility_mapping.core.extract_hotspot_polygons) -- the real
"where exactly" a segment's hazard score has been asking for, not just the
1km segment box or a single worst-pixel point.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from geoalchemy2 import Geometry

revision: str = "0012"
down_revision: Union[str, None] = "0011"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "susceptibility_hotspot_polygons",
        sa.Column("id", sa.UUID(), primary_key=True),
        sa.Column(
            "susceptibility_metric_id", sa.UUID(), sa.ForeignKey("susceptibility_metrics.id"),
            nullable=False, index=True,
        ),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("mean_score", sa.Float(), nullable=False),
        sa.Column("max_score", sa.Float(), nullable=False),
        sa.Column("area_m2", sa.Float(), nullable=False),
        sa.Column("pixel_count", sa.Integer(), nullable=False),
        sa.Column("geom", Geometry(geometry_type="GEOMETRY", srid=4326), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("susceptibility_hotspot_polygons")
