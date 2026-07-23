"""add mean_elevation_m to terrain_metrics

Revision ID: 0015
Revises: 0014
Create Date: 2026-07-23

Hand-written -- see 0002's docstring for why (postgis image's tiger_geocoder
tables confuse autogenerate). Adds the segment's mean elevation, computed from
the same real DEM tile segment_terrain_analysis already reads (8 m HMA where
available, else the fused GLO-30). Nullable so existing rows survive the
migration; back-filled by re-running segment_terrain_analysis. Needed by the
landslide hazard engine's snowmelt / rain-on-snow signal, which reconstructs
precip phase and melt at the *true segment elevation* against the forecast
freezing level (see landslide_hazard_engine/snowmelt.py).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0015"
down_revision: Union[str, None] = "0014"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("terrain_metrics", sa.Column("mean_elevation_m", sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column("terrain_metrics", "mean_elevation_m")
