"""add relative trigger grade to risk_assessments

Revision ID: 0017
Revises: 0016
Create Date: 2026-07-26

Hand-written -- see 0002's docstring for why.

Adds the adopted two-layer early-warning output: a *relative* trigger grade
(WATCH / ALERT) alongside the existing absolute `risk_level`. These are
deliberately separate columns rather than a replacement, because they answer
different questions and are validated on different evidence:

  risk_level      absolute 0-100 blend, bucketed by `landslide_hazard_level_
                  cutoffs`. Good at RANKING segments (AUC 0.878) and useless as
                  an alarm -- the static terrain floor is ~30, so any absolute
                  cutoff in the 30-35 range fires on 104/104 segments and 93%
                  of segment-days.
  trigger_grade   per-segment relative: is this segment's 7-day rainfall
                  unusual FOR THIS SEGMENT, against its own 21-year record.
                  Measured at 48.8% recall pooled over 43 dated positives
                  (25.0% on the strictly held-out landslides2023 set) with a
                  median load of ~42 alarm-days/year at WATCH.

`trigger_rain7d_pct` stores the percentile itself so the grade is auditable
after the fact rather than an opaque label.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0017"
down_revision: Union[str, None] = "0016"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("risk_assessments", sa.Column("trigger_grade", sa.String(), nullable=True))
    op.add_column("risk_assessments", sa.Column("trigger_rain7d_pct", sa.Float(), nullable=True))
    op.create_check_constraint(
        "ck_risk_assessments_trigger_grade",
        "risk_assessments",
        "trigger_grade IS NULL OR trigger_grade IN ('NONE', 'WATCH', 'ALERT')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_risk_assessments_trigger_grade", "risk_assessments", type_="check")
    op.drop_column("risk_assessments", "trigger_rain7d_pct")
    op.drop_column("risk_assessments", "trigger_grade")
