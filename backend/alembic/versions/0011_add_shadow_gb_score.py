"""add shadow_gb_score to risk_assessments

Revision ID: 0011
Revises: 0010
Create Date: 2026-07-19

Hand-written -- see 0002's docstring for why (postgis image's tiger_geocoder
tables confuse autogenerate). Adds the experimental Gradient Boosting
"shadow" score column -- nullable, display/comparison only, never used for
risk_level bucketing. See landslide_hazard_engine/shadow_model.py.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0011"
down_revision: Union[str, None] = "0010"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("risk_assessments", sa.Column("shadow_gb_score", sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column("risk_assessments", "shadow_gb_score")
