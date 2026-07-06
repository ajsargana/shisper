"""initial schema

Revision ID: 0001
Revises:
Create Date: 2026-07-04

Baseline migration: creates the PostGIS extension and every table declared on
Base.metadata. Generated from the ORM models directly (rather than hand-written
op.create_table calls) since this is the first revision — there is no prior
schema to diff against. Subsequent revisions should use
`alembic revision --autogenerate` against a running database.
"""
from typing import Sequence, Union

from alembic import op

from app.db.models import Base

revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS postgis")
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind)


def downgrade() -> None:
    bind = op.get_bind()
    Base.metadata.drop_all(bind=bind)
