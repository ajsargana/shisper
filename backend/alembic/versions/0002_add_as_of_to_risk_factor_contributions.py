"""add as_of to risk_factor_contributions

Revision ID: 0002
Revises: 0001
Create Date: 2026-07-08

Hand-written rather than `alembic revision --autogenerate`: this DB's postgis
image bundles the tiger_geocoder extension's own tables (place, state, faces,
addr, ...), which aren't part of Base.metadata, so autogenerate misreads them
as "removed" and emits drop_table for dozens of unrelated live PostGIS
tables. Only the one real, intended change is applied here.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "risk_factor_contributions",
        sa.Column("as_of", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("risk_factor_contributions", "as_of")
