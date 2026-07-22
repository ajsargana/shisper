"""add mean_twi to terrain_metrics

Revision ID: 0005
Revises: 0004
Create Date: 2026-07-11

Hand-written -- see 0002's docstring for why (postgis image's tiger_geocoder
tables confuse autogenerate).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: Union[str, None] = "0004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "terrain_metrics",
        sa.Column("mean_twi", sa.Float(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("terrain_metrics", "mean_twi")
