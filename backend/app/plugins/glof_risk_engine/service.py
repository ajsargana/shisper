"""Gathers the latest value of every GLOF risk factor from the DB, scores
them via core.compute_risk_score, and writes risk_assessments +
risk_factor_contributions. Triggered by every event that could plausibly move
the score (new lake metrics, weather, seismic activity, snow cover, DEM
hydrology) — cheap (DB reads + arithmetic, no raster I/O), so recomputing on
every upstream tick is fine."""

import math
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.aoi import AOI
from app.db.models.metrics import HydrologyMetric, LakeMetric, SnowCoverMetric
from app.db.models.risk import Alert, RiskAssessment, RiskFactorContribution
from app.db.models.seismic import SeismicAOIRelevance, SeismicEvent
from app.db.models.weather import WeatherObservation
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.registry import on_event
from app.events.types import EventPayload, EventType
from app.plugins.glof_risk_engine.core import FactorInput, compute_risk_score

PLUGIN_NAME = "glof_risk_engine"
PLUGIN_VERSION = "0.1.0"

# Factors with no real plugin behind them yet (see app/plugins/stubs/) — always
# reported as unavailable rather than defaulting to a raw value of 0, so they
# correctly reduce confidence_pct instead of silently dragging the score down.
STUB_BACKED_FACTORS = ("glacier_velocity_anomaly", "rockfall_activity", "moraine_stability_index")


async def _latest_lake_area_growth_rate(db: AsyncSession, aoi_id) -> tuple[float | None, datetime | None]:
    result = await db.execute(
        select(LakeMetric).where(LakeMetric.aoi_id == aoi_id).order_by(LakeMetric.observed_at.desc()).limit(1)
    )
    metric = result.scalar_one_or_none()
    if metric is None:
        return None, None
    value = metric.area_change_pct_7d if metric.area_change_pct_7d is not None else metric.area_change_pct_30d
    return value, metric.observed_at


async def _rainfall_intensity_mm_24h(db: AsyncSession, aoi_id) -> tuple[float | None, datetime | None]:
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    result = await db.execute(
        select(WeatherObservation).where(WeatherObservation.aoi_id == aoi_id, WeatherObservation.observed_at >= since)
    )
    rows = result.scalars().all()
    if not rows:
        return None, None
    latest_observed_at = max(r.observed_at for r in rows)
    return sum(r.precipitation_mm or 0.0 for r in rows), latest_observed_at


async def _snowmelt_rate_proxy(db: AsyncSession, aoi_id) -> tuple[float | None, datetime | None]:
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    temp_rows = (
        await db.execute(
            select(WeatherObservation).where(
                WeatherObservation.aoi_id == aoi_id, WeatherObservation.observed_at >= since
            )
        )
    ).scalars().all()
    temps = [r.temperature_c for r in temp_rows if r.temperature_c is not None]
    mean_temp_c = sum(temps) / len(temps) if temps else None
    latest_temp_at = max((r.observed_at for r in temp_rows), default=None)

    snow_rows = (
        await db.execute(
            select(SnowCoverMetric).where(SnowCoverMetric.aoi_id == aoi_id).order_by(SnowCoverMetric.observed_at.desc()).limit(2)
        )
    ).scalars().all()

    snow_loss_pct = 0.0
    if len(snow_rows) == 2:
        latest, previous = snow_rows
        snow_loss_pct = max(0.0, previous.snow_fraction_pct - latest.snow_fraction_pct)

    if mean_temp_c is None and not snow_rows:
        return None, None
    as_of_candidates = [t for t in (latest_temp_at, snow_rows[0].observed_at if snow_rows else None) if t is not None]
    as_of = max(as_of_candidates) if as_of_candidates else None
    return max(0.0, mean_temp_c or 0.0) + snow_loss_pct, as_of


async def _seismic_activity_score(db: AsyncSession, aoi_id) -> float | None:
    since = datetime.now(timezone.utc) - timedelta(days=30)
    result = await db.execute(
        select(SeismicEvent, SeismicAOIRelevance.distance_km)
        .join(SeismicAOIRelevance, SeismicAOIRelevance.seismic_event_id == SeismicEvent.id)
        .where(SeismicAOIRelevance.aoi_id == aoi_id, SeismicEvent.occurred_at >= since)
    )
    rows = result.all()
    if not rows:
        return None

    now = datetime.now(timezone.utc)
    total = 0.0
    for event, distance_km in rows:
        magnitude_component = max(0.0, min(1.0, (event.magnitude - 4.0) / 3.0))
        distance_decay = math.exp(-distance_km / 100.0)
        days_since = (now - event.occurred_at).total_seconds() / 86400.0
        time_decay = math.exp(-days_since / 30.0)
        total += magnitude_component * distance_decay * time_decay
    return min(1.0, total)


async def _latest_slope_instability(db: AsyncSession, aoi_id) -> tuple[float | None, datetime | None]:
    result = await db.execute(
        select(HydrologyMetric).where(HydrologyMetric.aoi_id == aoi_id).order_by(HydrologyMetric.computed_at.desc()).limit(1)
    )
    metric = result.scalar_one_or_none()
    if metric is None:
        return None, None
    return metric.mean_slope_deg, metric.computed_at


async def gather_factors(db: AsyncSession, aoi: AOI) -> list[FactorInput]:
    thresholds = aoi.config_snapshot["risk_thresholds"]
    weights = aoi.config_snapshot["risk_weights"]

    seismic_activity = await _seismic_activity_score(db, aoi.id)
    real_values = {
        "lake_area_growth_rate": await _latest_lake_area_growth_rate(db, aoi.id),
        "rainfall_intensity": await _rainfall_intensity_mm_24h(db, aoi.id),
        "snowmelt_rate": await _snowmelt_rate_proxy(db, aoi.id),
        # Live 30-day-decayed rolling aggregate, not a single dated reading --
        # no single as_of instant applies (see FactorInput.as_of docstring).
        "seismic_activity": (seismic_activity, None),
        "slope_instability": await _latest_slope_instability(db, aoi.id),
    }

    factors = []
    for name, (raw_value, as_of) in real_values.items():
        t = thresholds[name]
        factors.append(
            FactorInput(
                name=name, available=raw_value is not None, raw_value=raw_value,
                weight=weights[name], data_source="computed", low=t["low"], high=t["high"],
                as_of=as_of,
            )
        )
    for name in STUB_BACKED_FACTORS:
        t = thresholds[name]
        factors.append(
            FactorInput(
                name=name, available=False, raw_value=None, weight=weights[name],
                data_source="stub_plugin_not_implemented", low=t["low"], high=t["high"],
                notes="Awaiting a real plugin — see app/plugins/stubs/.",
            )
        )
    return factors


async def recalc_glof_risk(db: AsyncSession, aoi: AOI) -> RiskAssessment:
    factors = await gather_factors(db, aoi)
    result = compute_risk_score(factors, aoi.config_snapshot["risk_level_cutoffs"])

    now = datetime.now(timezone.utc)
    assessment = RiskAssessment(
        aoi_id=aoi.id, assessed_at=now, overall_score=result.overall_score,
        risk_level=result.risk_level, confidence_pct=result.confidence_pct,
        method_version=PLUGIN_VERSION, created_at=now,
    )
    db.add(assessment)
    await db.flush()

    for c in result.contributions:
        db.add(
            RiskFactorContribution(
                risk_assessment_id=assessment.id, factor_name=c.name, available=c.available,
                raw_value=c.raw_value, normalized_score=c.normalized_score, weight=c.weight,
                weighted_contribution=c.weighted_contribution, data_source=c.data_source, notes=c.notes,
                as_of=c.as_of,
            )
        )

    previous = (
        await db.execute(
            select(RiskAssessment)
            .where(RiskAssessment.aoi_id == aoi.id, RiskAssessment.id != assessment.id)
            .order_by(RiskAssessment.assessed_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()

    await db.commit()
    await db.refresh(assessment)

    await publish_event(
        db, EventType.RISK_GLOF_RECALCULATED,
        EventPayload(
            aoi_id=aoi.id,
            data={
                "risk_assessment_id": str(assessment.id),
                "overall_score": assessment.overall_score,
                "risk_level": assessment.risk_level,
                "confidence_pct": assessment.confidence_pct,
            },
        ),
    )

    if previous is None or previous.risk_level != assessment.risk_level:
        alert = Alert(
            aoi_id=aoi.id, risk_assessment_id=assessment.id, level=assessment.risk_level,
            message=(
                f"GLOF risk level changed to '{assessment.risk_level}' "
                f"(score {assessment.overall_score:.1f}/100, {assessment.confidence_pct:.0f}% confidence)"
            ),
            triggered_at=now,
        )
        db.add(alert)
        await db.commit()
        await db.refresh(alert)

        await publish_event(
            db, EventType.RISK_GLOF_THRESHOLD_CROSSED,
            EventPayload(
                aoi_id=aoi.id,
                data={
                    "alert_id": str(alert.id),
                    "risk_level": assessment.risk_level,
                    "overall_score": assessment.overall_score,
                    "message": alert.message,
                },
            ),
        )

    return assessment


async def _handle_recalc(aoi_id: str) -> None:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        aoi = (await db.execute(select(AOI).where(AOI.id == aoi_id))).scalar_one()
        if "risk_thresholds" not in aoi.config_snapshot:
            # Not a lake AOI (e.g. a corridor segment sharing this same event
            # bus for landslide_hazard_engine) -- nothing for GLOF to score.
            return
        await recalc_glof_risk(db, aoi)


async def recalc_glof_risk_for_all_active_aois() -> dict[str, dict]:
    """Entry point for the admin run-now endpoint — the risk engine has no
    external data source of its own to poll, so unlike the ingestion adapters
    this isn't also wired to an arq cron; it's driven by the trigger events
    below in normal operation."""
    sessionmaker = get_sessionmaker()
    results: dict[str, dict] = {}
    async with sessionmaker() as db:
        aois = (await db.execute(select(AOI).where(AOI.active.is_(True)))).scalars().all()
        for aoi in aois:
            if "risk_thresholds" not in aoi.config_snapshot:
                continue
            assessment = await recalc_glof_risk(db, aoi)
            results[aoi.code] = {
                "overall_score": assessment.overall_score,
                "risk_level": assessment.risk_level,
                "confidence_pct": assessment.confidence_pct,
            }
    return results


@on_event(
    EventType.METRICS_LAKE_RECALCULATED,
    EventType.METRICS_SNOW_RECALCULATED,
    EventType.WEATHER_OBSERVATION_INGESTED,
    EventType.WEATHER_FORECAST_INGESTED,
    EventType.SEISMIC_EVENT_DETECTED,
    EventType.DEM_HYDROLOGY_COMPLETED,
)
async def handle_risk_trigger(ctx, event_id: str, aoi_id: str | None, occurred_at: str, data: dict) -> None:
    if aoi_id is None:
        return
    await _handle_recalc(aoi_id)
