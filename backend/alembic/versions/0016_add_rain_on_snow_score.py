"""add rain_on_snow_score to risk_assessments

Revision ID: 0016
Revises: 0015
Create Date: 2026-07-23

Hand-written -- see 0002's docstring for why (postgis image's tiger_geocoder
tables confuse autogenerate). Adds the snowmelt / rain-on-snow early-warning
signal as a nullable, non-authoritative column -- same posture as
shadow_gb_score (0011): display / comparison only, never used for risk_level
bucketing. The rain-on-snow physics (landslide_hazard_engine/snowmelt.py) is
real and calibration-pending; once scripts/landslide_training fits a weight it
can be promoted to a full weighted factor. Populated on forecast assessments
(the freezing-level trajectory it needs is a forecast product).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0016"
down_revision: Union[str, None] = "0015"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("risk_assessments", sa.Column("rain_on_snow_score", sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column("risk_assessments", "rain_on_snow_score")
