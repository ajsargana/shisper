"""add forest_loss_metrics table

Revision ID: 0006
Revises: 0005
Create Date: 2026-07-11

Hand-written -- see 0002's docstring for why (postgis image's tiger_geocoder
tables confuse autogenerate).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: Union[str, None] = "0005"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "forest_loss_metrics",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("aoi_id", sa.Uuid(), nullable=False),
        sa.Column("source_version", sa.String(), nullable=False),
        sa.Column("baseline_tree_cover_pct", sa.Float(), nullable=False),
        sa.Column("cumulative_loss_pct_within_lookback", sa.Float(), nullable=False),
        sa.Column("lookback_years", sa.Integer(), nullable=False),
        sa.Column("resolution_m", sa.Float(), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["aoi_id"], ["aois.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_forest_loss_metrics_aoi_id"), "forest_loss_metrics", ["aoi_id"])


def downgrade() -> None:
    op.drop_index(op.f("ix_forest_loss_metrics_aoi_id"), table_name="forest_loss_metrics")
    op.drop_table("forest_loss_metrics")
