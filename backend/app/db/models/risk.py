import uuid
from datetime import datetime

from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, CreatedAtMixin, UUIDPKMixin

RISK_LEVELS = ("low", "moderate", "elevated", "high", "critical")
ASSESSMENT_KINDS = ("nowcast", "forecast")


class RiskAssessment(Base, UUIDPKMixin):
    __tablename__ = "risk_assessments"
    __table_args__ = (
        CheckConstraint(f"risk_level IN {RISK_LEVELS}", name="ck_risk_assessments_level"),
        CheckConstraint(f"kind IN {ASSESSMENT_KINDS}", name="ck_risk_assessments_kind"),
    )

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    assessed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    overall_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_level: Mapped[str] = mapped_column(String, nullable=False)
    confidence_pct: Mapped[float] = mapped_column(Float, nullable=False)
    method_version: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # Experimental Gradient Boosting "shadow" score (0-100), a real second
    # opinion alongside `overall_score` -- see landslide_hazard_engine/
    # shadow_model.py. Nullable: None whenever the shadow model artifact
    # isn't built yet or the segment lacks enough real factor coverage for
    # a trustworthy call, same "unavailable != a silent default" posture as
    # the primary score's `confidence_pct`. Never used for `risk_level`
    # bucketing or alerting -- display/comparison only.
    shadow_gb_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # "nowcast" (default, current live conditions) or "forecast" (projected
    # from Open-Meteo forecast rainfall -- see landslide_hazard_engine's
    # gather_factors_forecast). Existing GLOF/landslide nowcast call sites
    # never set this explicitly and get "nowcast" via the column default, so
    # no prior call site needed updating. Kept on the same table rather than
    # a sibling table since every other column (risk_level, contributions,
    # alerts) applies identically to both kinds -- only this tag and
    # `horizon_hours` differ.
    kind: Mapped[str] = mapped_column(String, nullable=False, default="nowcast", server_default="nowcast")
    # Forecast lead time in hours (e.g. 168 for a 7-day-ahead projection).
    # NULL for kind="nowcast" -- a nowcast has no lead time.
    horizon_hours: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Snowmelt / rain-on-snow early-warning score (0-100), a real physical
    # signal alongside `overall_score` -- see landslide_hazard_engine/
    # snowmelt.py. Same non-authoritative posture as `shadow_gb_score`:
    # display/comparison only, never used for `risk_level` bucketing. Nullable
    # and populated on forecast assessments only (it needs the forecast
    # freezing-level trajectory). Calibration-pending: promote to a weighted
    # factor once scripts/landslide_training fits a real weight for it.
    rain_on_snow_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # The adopted early-warning layer: "NONE" / "WATCH" / "ALERT" from
    # landslide_hazard_engine/relative_trigger.py. Deliberately NOT derived from
    # `overall_score` and never bucketed by the absolute cutoffs -- it asks a
    # different question ("is this segment's rainfall unusual for THIS segment")
    # on evidence validated differently (48.8% recall over 43 dated positives at
    # WATCH, ~42 alarm-days/yr). `risk_level` ranks where; this times when.
    # Nullable: a segment with no rainfall reading or no stored climatology gets
    # NULL rather than "NONE", because "no basis to judge" must not read as an
    # all-clear.
    trigger_grade: Mapped[str | None] = mapped_column(String, nullable=True)
    # The segment's own rainfall percentile behind that grade, kept so an alarm
    # stays auditable after the fact instead of being an opaque label.
    trigger_rain7d_pct: Mapped[float | None] = mapped_column(Float, nullable=True)


class RiskFactorContribution(Base, UUIDPKMixin):
    """One row per contributing factor per assessment — including unavailable
    stub-backed factors — so every score is fully explainable."""

    __tablename__ = "risk_factor_contributions"

    risk_assessment_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("risk_assessments.id"), nullable=False, index=True
    )
    factor_name: Mapped[str] = mapped_column(String, nullable=False)
    available: Mapped[bool] = mapped_column(Boolean, nullable=False)
    raw_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    normalized_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    weight: Mapped[float] = mapped_column(Float, nullable=False)
    weighted_contribution: Mapped[float | None] = mapped_column(Float, nullable=True)
    data_source: Mapped[str] = mapped_column(String, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Timestamp of the underlying observation this factor's raw_value came
    # from (e.g. the SMAP granule's day, the terrain raster's compute time) --
    # NULL for live rolling-window aggregates/static reference layers where a
    # single instant isn't meaningful, not for missing data (see `available`).
    as_of: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Alert(Base, UUIDPKMixin, CreatedAtMixin):
    __tablename__ = "alerts"

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    risk_assessment_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("risk_assessments.id"), nullable=False)
    level: Mapped[str] = mapped_column(String, nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    triggered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    acknowledged_by: Mapped[str | None] = mapped_column(String, nullable=True)
