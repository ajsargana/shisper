"""add max/p95 abs LOS displacement columns to insar_deformation_metrics

Revision ID: 0003
Revises: 0002
Create Date: 2026-07-09

Hand-written rather than `alembic revision --autogenerate` -- see 0002's
docstring: this DB's postgis image bundles tiger_geocoder's own tables,
which aren't part of Base.metadata, so autogenerate misreads them as
"removed" and emits drop_table for dozens of unrelated live PostGIS tables.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: Union[str, None] = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "insar_deformation_metrics",
        sa.Column("max_abs_los_displacement_mm", sa.Float(), nullable=True),
    )
    op.add_column(
        "insar_deformation_metrics",
        sa.Column("p95_abs_los_displacement_mm", sa.Float(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("insar_deformation_metrics", "p95_abs_los_displacement_mm")
    op.drop_column("insar_deformation_metrics", "max_abs_los_displacement_mm")
