"""add lithology_metrics table

Revision ID: 0007
Revises: 0006
Create Date: 2026-07-11

Hand-written -- see 0002's docstring for why (postgis image's tiger_geocoder
tables confuse autogenerate).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0007"
down_revision: Union[str, None] = "0006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "lithology_metrics",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("aoi_id", sa.Uuid(), nullable=False),
        sa.Column("lithology_class", sa.String(), nullable=False),
        sa.Column("susceptibility_score", sa.Float(), nullable=True),
        sa.Column("source", sa.String(), nullable=False),
        sa.Column("source_provider", sa.String(), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["aoi_id"], ["aois.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_lithology_metrics_aoi_id"), "lithology_metrics", ["aoi_id"])


def downgrade() -> None:
    op.drop_index(op.f("ix_lithology_metrics_aoi_id"), table_name="lithology_metrics")
    op.drop_table("lithology_metrics")
