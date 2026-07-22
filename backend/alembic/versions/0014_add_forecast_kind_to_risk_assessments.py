"""add kind/horizon_hours to risk_assessments

Revision ID: 0014
Revises: 0013
Create Date: 2026-07-22

Hand-written -- see 0002's docstring for why (postgis image's tiger_geocoder
tables confuse autogenerate). Adds the forecast-vs-nowcast tag and lead time
so landslide_hazard_engine's forecast recalc path (gather_factors_forecast)
can persist its own RiskAssessment rows on the same table, distinguished from
the existing nowcast rows -- see landslide_hazard_engine/service.py's
recalc_landslide_hazard_forecast.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0014"
down_revision: Union[str, None] = "0013"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "risk_assessments",
        sa.Column("kind", sa.String(), nullable=False, server_default="nowcast"),
    )
    op.add_column("risk_assessments", sa.Column("horizon_hours", sa.Integer(), nullable=True))
    op.create_check_constraint(
        "ck_risk_assessments_kind", "risk_assessments", "kind IN ('nowcast', 'forecast')"
    )


def downgrade() -> None:
    op.drop_constraint("ck_risk_assessments_kind", "risk_assessments", type_="check")
    op.drop_column("risk_assessments", "horizon_hours")
    op.drop_column("risk_assessments", "kind")
