import asyncio
from datetime import datetime, timedelta, timezone

import numpy as np
import rasterio
from fastapi import APIRouter, HTTPException
from geoalchemy2.shape import to_shape
from pydantic import BaseModel
from pyproj import Transformer
from shapely.geometry import mapping
from shapely.ops import transform as shapely_transform
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import DbSession
from app.api.routes.risk import _serialize_contribution
from app.plugins.glof_risk_engine.core import FactorInput
from app.plugins.landslide_hazard_engine.shadow_model import compute_shadow_score
from app.plugins.susceptibility_mapping.core import (
    extract_hotspot_polygons,
    pixel_susceptibility,
    susceptibility_stats,
)
from app.plugins.susceptibility_mapping.service import (
    HOTSPOT_MAX_COUNT,
    HOTSPOT_MIN_AREA_M2,
    RASTER_BACKED_FACTORS,
    SUSC_TERRAIN_PRODUCT_TYPES,
    _latest_raster_product,
    _segment_mask,
)
from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.geology import FaultTrace
from app.db.models.historical_events import HistoricalLandslideEvent
from app.db.models.hydrology_features import RiverFeature
from app.db.models.infrastructure import InfrastructureObject
from app.db.models.insar import InSARDeformationMetric, InSARJob
from app.db.models.metrics import SusceptibilityHotspotPolygon, SusceptibilityMetric, TerrainMetric
from app.db.models.rasters import RasterProduct
from app.db.models.risk import RiskAssessment, RiskFactorContribution
from app.db.models.weather import WeatherForecast, WeatherObservation
from app.plugins.landslide_hazard_engine.backtest import backtest_all_events
from app.plugins.landslide_hazard_engine.service import FORECAST_HORIZONS

router = APIRouter(prefix="/corridors", tags=["corridors"])


def _serialize_corridor(c: Corridor) -> dict:
    return {
        "id": str(c.id),
        "code": c.code,
        "name": c.name,
        "start_place_name": c.start_place_name,
        "end_place_name": c.end_place_name,
        "total_length_km": c.total_length_km,
        "segment_length_km": c.segment_length_km,
        "active": c.active,
        "config_version": c.config_version,
        "source_metadata": c.source_metadata,
    }


async def _get_corridor(db: AsyncSession, code: str) -> Corridor:
    result = await db.execute(select(Corridor).where(Corridor.code == code))
    corridor = result.scalar_one_or_none()
    if corridor is None:
        raise HTTPException(status_code=404, detail=f"Corridor '{code}' not found")
    return corridor


@router.get("")
async def list_corridors(db: DbSession) -> list[dict]:
    result = await db.execute(select(Corridor).order_by(Corridor.code))
    return [_serialize_corridor(c) for c in result.scalars().all()]


@router.get("/{code}")
async def get_corridor(code: str, db: DbSession) -> dict:
    corridor = await _get_corridor(db, code)
    return _serialize_corridor(corridor)


@router.get("/{code}/segments")
async def list_corridor_segments(code: str, db: DbSession) -> list[dict]:
    corridor = await _get_corridor(db, code)
    result = await db.execute(
        select(CorridorSegment, AOI)
        .join(AOI, CorridorSegment.aoi_id == AOI.id)
        .where(CorridorSegment.corridor_id == corridor.id)
        .order_by(CorridorSegment.segment_index)
    )

    rows = []
    for segment, aoi in result.all():
        terrain_result = await db.execute(
            select(TerrainMetric)
            .where(TerrainMetric.aoi_id == aoi.id)
            .order_by(TerrainMetric.computed_at.desc())
            .limit(1)
        )
        terrain = terrain_result.scalar_one_or_none()

        rows.append(
            {
                "code": segment.code,
                "segment_index": segment.segment_index,
                "aoi_id": str(aoi.id),
                "aoi_code": aoi.code,
                "chainage_start_km": segment.chainage_start_km,
                "chainage_end_km": segment.chainage_end_km,
                "centerline": mapping(to_shape(segment.centerline)),
                "boundary": mapping(to_shape(aoi.boundary)),
                "terrain_metrics": (
                    None
                    if terrain is None
                    else {
                        "mean_slope_deg": terrain.mean_slope_deg,
                        "max_slope_deg": terrain.max_slope_deg,
                        "mean_aspect_deg": terrain.mean_aspect_deg,
                        "mean_curvature": terrain.mean_curvature,
                        "mean_roughness_m": terrain.mean_roughness_m,
                        "mean_tpi_m": terrain.mean_tpi_m,
                        "relative_relief_m": terrain.relative_relief_m,
                        "flow_accumulation_max": terrain.flow_accumulation_max,
                        "stream_network_present": terrain.stream_network_present,
                        "computed_at": terrain.computed_at.isoformat(),
                    }
                ),
            }
        )
    return rows


@router.get("/{code}/infrastructure")
async def list_corridor_infrastructure(code: str, db: DbSession, object_type: str | None = None) -> list[dict]:
    corridor = await _get_corridor(db, code)
    query = select(InfrastructureObject).where(InfrastructureObject.corridor_id == corridor.id)
    if object_type is not None:
        query = query.where(InfrastructureObject.object_type == object_type)
    result = await db.execute(query.order_by(InfrastructureObject.object_type))

    return [
        {
            "id": str(obj.id),
            "object_type": obj.object_type,
            "name": obj.name,
            "osm_type": obj.osm_type,
            "osm_id": obj.osm_id,
            "geom": mapping(to_shape(obj.geom)),
            "nearest_segment_aoi_id": str(obj.nearest_segment_aoi_id) if obj.nearest_segment_aoi_id else None,
            "distance_to_nearest_segment_m": obj.distance_to_nearest_segment_m,
            "tags": obj.tags,
        }
        for obj in result.scalars().all()
    ]


@router.get("/{code}/historical-landslides")
async def list_corridor_historical_landslides(code: str, db: DbSession) -> list[dict]:
    corridor = await _get_corridor(db, code)
    result = await db.execute(
        select(HistoricalLandslideEvent)
        .where(HistoricalLandslideEvent.corridor_id == corridor.id)
        .order_by(HistoricalLandslideEvent.event_date.desc())
    )
    return [
        {
            "id": str(e.id),
            "source": e.source,
            "source_event_id": e.source_event_id,
            "title": e.title,
            "location_description": e.location_description,
            "location_accuracy_km": e.location_accuracy_km,
            "category": e.category,
            "trigger": e.trigger,
            "size": e.size,
            "setting": e.setting,
            "fatality_count": e.fatality_count,
            "injury_count": e.injury_count,
            "event_date": e.event_date.isoformat() if e.event_date else None,
            "geom": mapping(to_shape(e.geom)),
            "nearest_segment_aoi_id": str(e.nearest_segment_aoi_id) if e.nearest_segment_aoi_id else None,
            "distance_to_nearest_segment_m": e.distance_to_nearest_segment_m,
            "source_link": e.source_link,
        }
        for e in result.scalars().all()
    ]


@router.get("/{code}/rivers")
async def list_corridor_rivers(code: str, db: DbSession) -> list[dict]:
    corridor = await _get_corridor(db, code)
    result = await db.execute(select(RiverFeature).where(RiverFeature.corridor_id == corridor.id))
    return [
        {
            "id": str(r.id),
            "osm_way_id": r.osm_way_id,
            "waterway_type": r.waterway_type,
            "name": r.name,
            "geom": mapping(to_shape(r.geom)),
        }
        for r in result.scalars().all()
    ]


@router.get("/{code}/faults")
async def list_corridor_faults(code: str, db: DbSession) -> list[dict]:
    corridor = await _get_corridor(db, code)
    result = await db.execute(select(FaultTrace).where(FaultTrace.corridor_id == corridor.id))
    return [
        {
            "id": str(f.id),
            "source": f.source,
            "source_catalog_id": f.source_catalog_id,
            "slip_type": f.slip_type,
            "average_dip": f.average_dip,
            "average_rake": f.average_rake,
            "net_slip_rate": f.net_slip_rate,
            "epistemic_quality": f.epistemic_quality,
            "geom": mapping(to_shape(f.geom)),
        }
        for f in result.scalars().all()
    ]


async def _latest_assessment_with_factors(
    db: DbSession, aoi_id, kind: str, horizon_hours: int | None = None,
) -> dict | None:
    # horizon_hours pins a specific forecast lead time: the multi-horizon fan
    # writes several kind="forecast" rows per cycle at near-identical
    # assessed_at, so ordering by assessed_at alone would return an arbitrary
    # horizon. None (the nowcast case, and the "most imminent forecast"
    # convenience) falls back to plain most-recent.
    stmt = select(RiskAssessment).where(
        RiskAssessment.aoi_id == aoi_id, RiskAssessment.kind == kind,
    )
    if horizon_hours is not None:
        stmt = stmt.where(RiskAssessment.horizon_hours == horizon_hours)
    assessment = (
        await db.execute(stmt.order_by(RiskAssessment.assessed_at.desc()).limit(1))
    ).scalar_one_or_none()
    if assessment is None:
        return None

    contribution_rows = (
        await db.execute(
            select(RiskFactorContribution).where(RiskFactorContribution.risk_assessment_id == assessment.id)
        )
    ).scalars().all()

    return {
        "overall_score": assessment.overall_score,
        "risk_level": assessment.risk_level,
        "confidence_pct": assessment.confidence_pct,
        "assessed_at": assessment.assessed_at.isoformat(),
        "method_version": assessment.method_version,
        "horizon_hours": assessment.horizon_hours,
        # Experimental Gradient Boosting second opinion -- display/comparison
        # only, never used for `risk_level` (see shadow_model.py). None
        # whenever the shadow model wasn't available or didn't have enough
        # real factor coverage for this assessment (always None for
        # kind="forecast" -- see recalc_landslide_hazard_forecast's
        # docstring for why the shadow model never runs on a projected
        # factor set).
        "shadow_gb_score": assessment.shadow_gb_score,
        # Real snowmelt / rain-on-snow early-warning signal (snowmelt.py),
        # display only, never used for `risk_level`. Populated on forecast
        # assessments where the segment has a DEM elevation and freezing-level
        # data exists; None otherwise (a disclosed absence, not a zero).
        "rain_on_snow_score": assessment.rain_on_snow_score,
        # The relative early-warning layer (relative_trigger.py), a second and
        # independent axis from `risk_level`: that ranks WHERE, this times WHEN.
        # Deliberately not folded into the level or the score -- a segment can be
        # critical-but-quiet or moderate-but-ALERT, and collapsing the two would
        # destroy the distinction the layer exists to draw. None means "no basis
        # to judge" (no rainfall reading or no stored climatology for this
        # segment), which a consumer must not render as an all-clear.
        "trigger_grade": assessment.trigger_grade,
        # The segment's own rain_7d percentile behind that grade, so an alarm
        # stays auditable rather than being an opaque label.
        "trigger_rain7d_pct": assessment.trigger_rain7d_pct,
        "factors": [_serialize_contribution(c) for c in contribution_rows],
    }


@router.get("/{code}/hazard")
async def list_corridor_hazard(code: str, db: DbSession) -> list[dict]:
    """Latest landslide hazard assessment per segment, with the full
    per-factor breakdown (available/unavailable, raw/normalized value,
    weight, contribution) so every score is traceable to real stored data,
    never an opaque number. `hazard_assessment` is always the live nowcast
    (kind="nowcast"); `hazard_forecasts` is the per-lead-time fan
    (kind="forecast", one entry per `FORECAST_HORIZONS`, shortest lead first,
    see landslide_hazard_engine's gather_factors_forecast) so a consumer can
    see *when* the projected hazard rises, not just that it does.
    `hazard_forecast` (singular) is retained for back-compat as the most
    imminent available horizon. Both are kept separate from
    `hazard_assessment` rather than picked by most-recent `assessed_at`,
    since a forecast recalc can land after the last nowcast recalc without
    meaning "today's live conditions changed"."""
    corridor = await _get_corridor(db, code)
    result = await db.execute(
        select(CorridorSegment, AOI)
        .join(AOI, CorridorSegment.aoi_id == AOI.id)
        .where(CorridorSegment.corridor_id == corridor.id)
        .order_by(CorridorSegment.segment_index)
    )
    segments = result.all()

    rows = []
    for segment, aoi in segments:
        forecasts = []
        for horizon_hours in FORECAST_HORIZONS:
            fc = await _latest_assessment_with_factors(db, aoi.id, "forecast", horizon_hours=horizon_hours)
            if fc is not None:
                forecasts.append(fc)
        rows.append(
            {
                "code": segment.code,
                "segment_index": segment.segment_index,
                "aoi_id": str(aoi.id),
                "chainage_start_km": segment.chainage_start_km,
                "chainage_end_km": segment.chainage_end_km,
                "hazard_assessment": await _latest_assessment_with_factors(db, aoi.id, "nowcast"),
                # Most imminent horizon (FORECAST_HORIZONS is shortest-first),
                # back-compat with the pre-fan single-forecast shape.
                "hazard_forecast": forecasts[0] if forecasts else None,
                "hazard_forecasts": forecasts,
            }
        )
    return rows


@router.get("/{code}/hazard/backtest")
async def backtest_corridor_hazard(code: str, db: DbSession) -> dict:
    """Resimulates the hazard engine against every real historical landslide
    event's actual date (not today's snapshot) -- see
    app/plugins/landslide_hazard_engine/backtest.py for the real methodology
    and honest limitations (n is small, no false-positive rate is computable
    from COOLR's positive-only data, several factors are Tier-2-deferred)."""
    corridor = await _get_corridor(db, code)
    return await backtest_all_events(db, corridor)


class ShadowPredictRequest(BaseModel):
    # {factor_name: raw_value}. Any subset of the hazard factors; the frozen
    # GB artifact imputes the rest from its own training medians and only
    # returns a score when >= half its features are real (MIN_AVAILABLE_FRACTION).
    factors: dict[str, float]


@router.post("/{code}/hazard/shadow-predict")
async def shadow_predict(code: str, body: ShadowPredictRequest) -> dict:
    """Run the real frozen Gradient Boosting shadow model on an arbitrary set
    of factor raw values -- the same `compute_shadow_score` the live pipeline
    calls, so the viewer's what-if simulator gets the actual ML second opinion
    for the user's edited inputs, not a client-side re-implementation. The
    artifact carries its own frozen normalization thresholds (it never reads
    the live corridor config), so passing raw factor values is correct. `code`
    is accepted for route symmetry but unused -- the shadow model is
    corridor-agnostic (one artifact, trained cross-corridor)."""
    real_values: dict[str, tuple[float | None, object]] = {
        name: (float(v), None) for name, v in body.factors.items() if v is not None
    }
    try:
        result = compute_shadow_score(real_values)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Shadow GB model artifact not built yet")
    return {
        "shadow_gb_score": result.score,
        "n_available": result.n_available,
        "n_total": result.n_total,
        "available_factors": result.available_factors,
        "imputed_factors": result.imputed_factors,
        "source": result.source,
    }


# Both sides of the rainfall breakdown are exactly 7 rolling 24h buckets
# anchored at `now`, so the observed side's total reproduces the same
# antecedent 7-day accumulation the hazard engine scores (rainfall_analysis
# uses `now - timedelta(days=7)`), and the forecast side is its forward mirror.
_RAIN_SERIES_DAYS = 7
_SECONDS_PER_DAY = 86400


@router.get("/{code}/segments/{aoi_code}/rainfall-series")
async def segment_rainfall_series(code: str, aoi_code: str, db: DbSession) -> dict:
    """Daily rainfall for one segment: the last 7 days *observed*
    (weather_observations) and the next 7 days *forecast* (weather_forecasts,
    latest issue only), each returned as standalone per-day buckets so the
    viewer can show both the standalone daily amounts and a running cumulative.

    The seven observed buckets are rolling 24h windows ending at `now`, so their
    sum equals the `rainfall_7d` antecedent value the landslide hazard engine
    already scores (rainfall_analysis/service.py). The seven forecast buckets
    are the mirror-image forward windows from the most recent Open-Meteo
    forecast issue (open_meteo splits each fetch into past observations + future
    forecasts, so the future half is genuinely a forecast, never leaked)."""
    await _get_corridor(db, code)  # 404s on an unknown corridor, route symmetry
    aoi = (await db.execute(select(AOI).where(AOI.code == aoi_code))).scalar_one_or_none()
    if aoi is None:
        raise HTTPException(status_code=404, detail=f"segment AOI '{aoi_code}' not found")

    now = datetime.now(timezone.utc)
    past_start = now - timedelta(days=_RAIN_SERIES_DAYS)
    future_end = now + timedelta(days=_RAIN_SERIES_DAYS)

    obs_rows = (
        await db.execute(
            select(WeatherObservation.observed_at, WeatherObservation.precipitation_mm).where(
                WeatherObservation.aoi_id == aoi.id,
                WeatherObservation.source == "open_meteo",
                WeatherObservation.observed_at >= past_start,
                WeatherObservation.observed_at <= now,
            )
        )
    ).all()

    # Latest forecast issue only -- weather_forecasts keeps every past issue for
    # the same valid_at (unique on issued+valid), and mixing issues would double
    # count the overlapping horizon.
    latest_issue = (
        await db.execute(
            select(func.max(WeatherForecast.forecast_issued_at)).where(
                WeatherForecast.aoi_id == aoi.id, WeatherForecast.source == "open_meteo"
            )
        )
    ).scalar_one_or_none()

    fc_rows = []
    if latest_issue is not None:
        fc_rows = (
            await db.execute(
                select(
                    WeatherForecast.valid_at,
                    WeatherForecast.precipitation_mm,
                    WeatherForecast.precipitation_probability_pct,
                ).where(
                    WeatherForecast.aoi_id == aoi.id,
                    WeatherForecast.source == "open_meteo",
                    WeatherForecast.forecast_issued_at == latest_issue,
                    WeatherForecast.valid_at > now,
                    WeatherForecast.valid_at <= future_end,
                )
            )
        ).all()

    # Bucket index 0 is the window nearest `now` on each side.
    past_precip = [0.0] * _RAIN_SERIES_DAYS
    past_has_data = [False] * _RAIN_SERIES_DAYS
    for observed_at, precip in obs_rows:
        if precip is None:
            continue
        idx = int((now - observed_at).total_seconds() // _SECONDS_PER_DAY)
        if 0 <= idx < _RAIN_SERIES_DAYS:
            past_precip[idx] += precip
            past_has_data[idx] = True

    fc_precip = [0.0] * _RAIN_SERIES_DAYS
    fc_prob = [None] * _RAIN_SERIES_DAYS  # type: list[float | None]
    fc_has_data = [False] * _RAIN_SERIES_DAYS
    for valid_at, precip, prob in fc_rows:
        idx = int((valid_at - now).total_seconds() // _SECONDS_PER_DAY)
        if 0 <= idx < _RAIN_SERIES_DAYS:
            if precip is not None:
                fc_precip[idx] += precip
                fc_has_data[idx] = True
            if prob is not None:
                fc_prob[idx] = prob if fc_prob[idx] is None else max(fc_prob[idx], prob)

    past = []
    for idx in range(_RAIN_SERIES_DAYS - 1, -1, -1):  # oldest -> newest for a left-to-right chart
        past.append(
            {
                "day_offset": -(idx + 1),
                "window_start": (now - timedelta(days=idx + 1)).isoformat(),
                "window_end": (now - timedelta(days=idx)).isoformat(),
                "precip_mm": round(past_precip[idx], 2),
                "has_data": past_has_data[idx],
            }
        )

    forecast = []
    for idx in range(_RAIN_SERIES_DAYS):  # now -> future
        forecast.append(
            {
                "day_offset": idx + 1,
                "window_start": (now + timedelta(days=idx)).isoformat(),
                "window_end": (now + timedelta(days=idx + 1)).isoformat(),
                "precip_mm": round(fc_precip[idx], 2),
                "precip_prob_pct": (None if fc_prob[idx] is None else round(fc_prob[idx])),
                "has_data": fc_has_data[idx],
            }
        )

    return {
        "aoi_code": aoi_code,
        "generated_at": now.isoformat(),
        "forecast_issued_at": latest_issue.isoformat() if latest_issue is not None else None,
        "observed_total_7d_mm": round(sum(past_precip), 2),
        "forecast_total_7d_mm": round(sum(fc_precip), 2),
        "forecast_available": bool(fc_rows),
        "past": past,
        "forecast": forecast,
    }


@router.get("/{code}/insar/jobs")
async def list_corridor_insar_jobs(code: str, db: DbSession) -> list[dict]:
    corridor = await _get_corridor(db, code)
    result = await db.execute(
        select(InSARJob).where(InSARJob.corridor_id == corridor.id).order_by(InSARJob.submitted_at.desc())
    )
    return [
        {
            "id": str(j.id),
            "hyp3_job_id": j.hyp3_job_id,
            "reference_scene": j.reference_scene,
            "secondary_scene": j.secondary_scene,
            "temporal_baseline_days": j.temporal_baseline_days,
            "relative_orbit": j.relative_orbit,
            "flight_direction": j.flight_direction,
            "status": j.status,
            "submitted_at": j.submitted_at.isoformat(),
            "completed_at": j.completed_at.isoformat() if j.completed_at else None,
            "error_message": j.error_message,
        }
        for j in result.scalars().all()
    ]


@router.get("/{code}/insar/deformation")
async def list_corridor_insar_deformation(code: str, db: DbSession) -> list[dict]:
    """Latest real InSAR deformation measurement per segment -- same
    latest-per-AOI convention as /hazard and /susceptibility (`DISTINCT ON`
    + `ORDER BY aoi_id, computed_at DESC`). Two real, live-verified bugs
    fixed together here:

    1. Missing the latest-per-AOI filter entirely: every historical
       measurement for every past HyP3 job (8834 rows across this corridor's
       104 segments) was returned and plotted as a hotspot marker, not just
       the current one -- the direct cause of markers piling up heavily
       along the corridor in the viewer.
    2. Scoped by `InSARJob.corridor_id` alone, not through `CorridorSegment`
       like every sibling endpoint in this file -- the offline regional
       calibration's training/pseudo-absence AOIs (`training_kkh172patch1_
       neg_*`, scattered across the wider region, not real 1km road
       segments) got their InSAR jobs tagged with this same corridor_id
       (reusing the corridor's job-management/quota plumbing), so this
       endpoint was also returning ~130 real-but-unrelated hotspot markers
       scattered up to ~150km outside the corridor's own extent -- the
       direct cause of markers appearing to be "behind the mountains" or
       far from the actual road. Joining through `CorridorSegment` (this
       corridor's real 104 segments only, exactly like /hazard and
       /susceptibility already do) fixes both at once."""
    corridor = await _get_corridor(db, code)
    result = await db.execute(
        select(InSARDeformationMetric, AOI, InSARJob)
        .join(AOI, InSARDeformationMetric.aoi_id == AOI.id)
        .join(InSARJob, InSARDeformationMetric.insar_job_id == InSARJob.id)
        .join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
        .where(CorridorSegment.corridor_id == corridor.id)
        .distinct(InSARDeformationMetric.aoi_id)
        .order_by(InSARDeformationMetric.aoi_id, InSARDeformationMetric.computed_at.desc())
    )
    rows = [
        {
            "aoi_code": aoi.code,
            "mean_los_displacement_mm": metric.mean_los_displacement_mm,
            "mean_vertical_displacement_mm": metric.mean_vertical_displacement_mm,
            # Display-only hotspot context -- not fed into the hazard engine's
            # weighted score, which stays on the mean. A segment whose mean
            # looks small but whose max/p95 is much larger has one sub-area
            # deforming faster than the segment-wide average suggests.
            "max_abs_los_displacement_mm": metric.max_abs_los_displacement_mm,
            "p95_abs_los_displacement_mm": metric.p95_abs_los_displacement_mm,
            "max_abs_los_hotspot_lat": metric.max_abs_los_hotspot_lat,
            "max_abs_los_hotspot_lon": metric.max_abs_los_hotspot_lon,
            "coherence_mean": metric.coherence_mean,
            "valid_pixel_fraction": metric.valid_pixel_fraction,
            "reference_scene": job.reference_scene,
            "secondary_scene": job.secondary_scene,
            "temporal_baseline_days": job.temporal_baseline_days,
            "computed_at": metric.computed_at.isoformat(),
        }
        for metric, aoi, job in result.all()
    ]
    rows.sort(key=lambda r: r["aoi_code"])
    return rows


@router.get("/{code}/vegetation-hotspots")
async def list_corridor_vegetation_hotspots(code: str, db: DbSession) -> list[dict]:
    """Latest real ndvi_change/bsi hotspot per segment -- same display-only
    convention as InSAR's max_abs_los_hotspot_lat/lon: the value AND its
    real pixel location, never fed into the hazard engine's weighted score
    (which stays on mean_ndvi_change/mean_bsi). One request for the whole
    corridor, not one per segment, matching /hazard and /insar/deformation."""
    corridor = await _get_corridor(db, code)

    async def _latest_per_segment(product_type: str) -> dict:
        result = await db.execute(
            select(RasterProduct, AOI.code)
            .join(AOI, RasterProduct.aoi_id == AOI.id)
            .join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
            .where(CorridorSegment.corridor_id == corridor.id, RasterProduct.product_type == product_type)
            .distinct(RasterProduct.aoi_id)
            .order_by(RasterProduct.aoi_id, RasterProduct.produced_at.desc())
        )
        return {aoi_code: raster for raster, aoi_code in result.all()}

    ndvi_by_segment = await _latest_per_segment("ndvi_change")
    bsi_by_segment = await _latest_per_segment("bsi")

    rows = []
    for aoi_code in set(ndvi_by_segment) | set(bsi_by_segment):
        ndvi = ndvi_by_segment.get(aoi_code)
        bsi = bsi_by_segment.get(aoi_code)
        rows.append(
            {
                "aoi_code": aoi_code,
                "min_ndvi_change": ndvi.metadata_.get("min_ndvi_change") if ndvi else None,
                "min_ndvi_hotspot_lat": ndvi.metadata_.get("min_ndvi_hotspot_lat") if ndvi else None,
                "min_ndvi_hotspot_lon": ndvi.metadata_.get("min_ndvi_hotspot_lon") if ndvi else None,
                "max_bsi": bsi.metadata_.get("max_bsi") if bsi else None,
                "max_bsi_hotspot_lat": bsi.metadata_.get("max_bsi_hotspot_lat") if bsi else None,
                "max_bsi_hotspot_lon": bsi.metadata_.get("max_bsi_hotspot_lon") if bsi else None,
            }
        )
    return rows


@router.get("/{code}/susceptibility")
async def list_corridor_susceptibility(code: str, db: DbSession) -> list[dict]:
    """Latest per-pixel susceptibility summary per processed segment (at each
    raster's own DEM-native resolution -- ~8m HMA or 30m GLO-30, see
    resolution_m/dem_source):
    p95/max + the real worst-pixel location (a single hot cell stays
    visible even when the segment mean is tame), plus everything the viewer
    needs to drape the colorized raster (image_url + WGS84 bounds, stored at
    raster write time). Only segments inside the corridor's configured
    susceptibility range appear -- absence means "not processed at full
    resolution", not "zero susceptibility"."""
    corridor = await _get_corridor(db, code)
    result = await db.execute(
        select(SusceptibilityMetric, RasterProduct, AOI.code, CorridorSegment.segment_index)
        .join(AOI, SusceptibilityMetric.aoi_id == AOI.id)
        .join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
        .join(RasterProduct, SusceptibilityMetric.raster_product_id == RasterProduct.id)
        .where(CorridorSegment.corridor_id == corridor.id)
        .distinct(SusceptibilityMetric.aoi_id)
        .order_by(SusceptibilityMetric.aoi_id, SusceptibilityMetric.computed_at.desc())
    )
    metrics_rasters_codes = result.all()
    metric_ids = [metric.id for metric, _raster, _code, _idx in metrics_rasters_codes]
    hotspots_by_metric_id: dict = {}
    if metric_ids:
        hotspot_rows = (
            await db.execute(
                select(SusceptibilityHotspotPolygon)
                .where(SusceptibilityHotspotPolygon.susceptibility_metric_id.in_(metric_ids))
                .order_by(SusceptibilityHotspotPolygon.susceptibility_metric_id, SusceptibilityHotspotPolygon.rank)
            )
        ).scalars().all()
        for h in hotspot_rows:
            hotspots_by_metric_id.setdefault(h.susceptibility_metric_id, []).append(
                {
                    "rank": h.rank,
                    "mean_score": h.mean_score,
                    "max_score": h.max_score,
                    "area_m2": h.area_m2,
                    "pixel_count": h.pixel_count,
                    "geometry": mapping(to_shape(h.geom)),
                }
            )

    rows = [
        {
            "aoi_code": aoi_code,
            "segment_index": segment_index,
            "mean_score": metric.mean_score,
            "p95_score": metric.p95_score,
            "max_score": metric.max_score,
            "max_score_hotspot_lat": metric.max_score_hotspot_lat,
            "max_score_hotspot_lon": metric.max_score_hotspot_lon,
            "pct_pixels_at_or_above_elevated": metric.pct_pixels_at_or_above_elevated,
            "valid_pixel_count": metric.valid_pixel_count,
            "resolution_m": metric.resolution_m,
            "confidence_pct": metric.confidence_pct,
            "computed_at": metric.computed_at.isoformat(),
            "image_url": f"/aois/{aoi_code}/raster/susceptibility/image.png",
            "bounds": raster.metadata_.get("bounds_wgs84"),
            "dem_source": raster.metadata_.get("dem_source"),
            "hma_pixel_fraction": raster.metadata_.get("hma_pixel_fraction"),
            # Real vectorized footprint(s) of contiguous elevated-or-above
            # patches within this segment (up to 3, ranked by max_score) --
            # empty, not fabricated, whenever no pixel actually crosses the
            # corridor's `elevated` cutoff. See susceptibility_mapping/
            # core.py's extract_hotspot_polygons.
            "hotspot_polygons": hotspots_by_metric_id.get(metric.id, []),
        }
        for metric, raster, aoi_code, segment_index in metrics_rasters_codes
    ]
    rows.sort(key=lambda r: r["segment_index"])
    return rows


# Footprint localization floor: the what-if hazard footprint is capped to the
# segment's own worst ~(100-this)% of pixels, so a spatially-uniform rainfall
# lift intensifies the real initiation zone instead of flooding the whole
# segment once every pixel clears the absolute cutoff (per-pixel contrast here
# is terrain-only, ~3% of hazard weight -> a ~3pt spread, all-or-nothing at a
# single absolute threshold).
LOCALIZE_PERCENTILE = 95.0

# Larsen et al. (2010) landslide volume-area scaling V = eps * A^gamma for
# soil/shallow (rain-triggered) failures -- the SAME law the 3D runout engine's
# releaseSlab uses, so a what-if release fed into it is mass-consistent. Used
# to turn the real per-pixel source area of the initiation footprint into a
# release volume (and thus a mean failure depth = V/A), instead of the viewer's
# coarse 10^4 m^3 volume-slider floor.
LARSEN_SOIL_EPS = 0.146
LARSEN_SOIL_GAMMA = 1.332


class SusceptibilitySimRequest(BaseModel):
    # {factor_name: raw_value} -- the full simulated factor set from the
    # viewer's what-if panel. The four raster-backed terrain factors
    # (slope/curvature/terrain_roughness/twi) here are IGNORED: they keep their
    # real per-pixel values from the segment's stored terrain rasters (the
    # whole point of a spatial decomposition), while every OTHER factor
    # (rainfall, seismic, toe erosion, soil moisture, ...) is applied uniformly
    # across the segment at the simulated value. Factors absent from the dict
    # are treated as unavailable, exactly like the segment engine.
    factors: dict[str, float]


@router.post("/{code}/segments/{aoi_code}/susceptibility-sim")
async def susceptibility_sim(code: str, aoi_code: str, body: SusceptibilitySimRequest, db: DbSession) -> dict:
    """Recompute ONE segment's per-pixel susceptibility footprint under
    simulated (what-if) factor values, live -- so raising the rainfall/seismic
    sliders actually grows, shrinks or reveals the real slide-prone
    footprint(s) on the map instead of the static precomputed layer that
    ignores the simulator.

    Identical math to the offline `susceptibility_mapping` plugin
    (`pixel_susceptibility` -> boundary mask -> `extract_hotspot_polygons`),
    but the constant (non-terrain) factors take the viewer's simulated values.
    The terrain factors stay the real per-pixel GLO-30 rasters
    `segment_terrain_analysis` wrote (30m). This endpoint deliberately does NOT
    re-fetch and re-derive the 8m HMA DEM (seconds of network + reproject per
    call, unusable interactively), so its polygons are 30m even for a segment
    whose static layer is 8m -- disclosed in `resolution_m`, never claimed as
    8m. Fast enough to call on a debounced slider drag: four small GeoTIFF
    reads + numpy, run off the event loop."""
    await _get_corridor(db, code)  # 404s on an unknown corridor, route symmetry
    aoi = (await db.execute(select(AOI).where(AOI.code == aoi_code))).scalar_one_or_none()
    if aoi is None:
        raise HTTPException(status_code=404, detail=f"segment AOI '{aoi_code}' not found")

    cfg = aoi.config_snapshot
    try:
        thresholds = cfg["landslide_hazard_thresholds"]
        weights = cfg["landslide_hazard_weights"]
        cutoffs = cfg["landslide_hazard_level_cutoffs"]
    except KeyError:
        raise HTTPException(status_code=409, detail=f"{aoi_code} has no landslide hazard config")

    # Prefer the per-pixel terrain rasters the susceptibility layer actually
    # scored (true 8m on the HMA path) so the what-if matches the stored layer
    # exactly; fall back to the 30m GLO-30 dem_* rasters for a segment never
    # processed at full resolution. One source for all four factors -- mixing
    # grids would break shape consistency.
    async def _load_terrain(product_map: dict[str, str]):
        arrays: dict[str, np.ndarray] = {}
        ref = None  # (transform, crs, resolution_m)
        for factor_name, product_type in product_map.items():
            product = await _latest_raster_product(db, aoi.id, product_type)
            if product is None:
                return None
            with rasterio.open(product.file_path) as src:
                arrays[factor_name] = src.read(1)
                if ref is None:
                    ref = (src.transform, src.crs, product.resolution_m)
        return arrays, ref

    loaded = await _load_terrain(SUSC_TERRAIN_PRODUCT_TYPES) or await _load_terrain(RASTER_BACKED_FACTORS)
    if loaded is None:
        raise HTTPException(
            status_code=409,
            detail=f"no per-pixel terrain rasters for {aoi_code} yet -- run segment-terrain / susceptibility first",
        )
    raster_arrays, ref = loaded
    transform, crs, resolution_m = ref

    if len({a.shape for a in raster_arrays.values()}) > 1:
        raise HTTPException(status_code=409, detail=f"{aoi_code} terrain rasters disagree on grid shape")

    # The non-terrain factors carry the simulated values. Availability mirrors
    # the viewer's sim panel (every simulated factor is active); a factor the
    # client omits simply doesn't contribute, same as the segment engine.
    constant_factors = [
        FactorInput(
            name=name, available=True, raw_value=float(value),
            weight=float(weights.get(name, 0.0)), data_source="what-if simulation",
        )
        for name, value in body.factors.items()
        if name not in RASTER_BACKED_FACTORS and name in weights
    ]

    def _compute() -> dict:
        score = pixel_susceptibility(raster_arrays, constant_factors, thresholds, weights)
        inside = _segment_mask(aoi, crs, transform, score.shape)
        score = np.where(inside, score, np.nan)
        stats = susceptibility_stats(score, elevated_cutoff=float(cutoffs["elevated"]))
        if stats is None:
            return {"error": "segment mask left no valid pixels -- boundary/raster grid mismatch"}
        # Rainfall (and every other constant factor) is spatially uniform, so it
        # lifts the whole segment across the absolute `elevated` cutoff at once
        # -- flooding the map purple -- while the real initiation location is
        # set entirely by terrain (only ~3% of the hazard weight, but the ONLY
        # per-pixel signal, so it alone ranks the pixels). Thresholding at the
        # segment's own p95 as a floor keeps the footprint to the worst ~5% sub-
        # area (the actual predicted failure zone) instead of the whole
        # segment; the absolute cutoff still gates it so a genuinely benign
        # segment stays empty rather than always painting its "least-safe 5%".
        valid = score[np.isfinite(score)]
        localize_floor = float(np.percentile(valid, LOCALIZE_PERCENTILE))
        threshold = max(float(cutoffs["elevated"]), localize_floor)
        hotspots = extract_hotspot_polygons(
            score, transform, resolution_m, threshold=threshold,
            min_area_m2=HOTSPOT_MIN_AREA_M2, max_polygons=HOTSPOT_MAX_COUNT,
        )
        to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        row, col = stats.max_pixel_rowcol
        x, y = rasterio.transform.xy(transform, row, col)
        hotspot_lon, hotspot_lat = to_wgs84.transform(x, y)
        polygons = []
        for rank, h in enumerate(hotspots, start=1):
            geom_wgs84 = shapely_transform(lambda x, y, z=None: to_wgs84.transform(x, y), h.geometry)
            polygons.append({
                "rank": rank, "mean_score": h.mean_score, "max_score": h.max_score,
                "area_m2": h.area_m2, "pixel_count": h.pixel_count, "geometry": mapping(geom_wgs84),
            })
        # Per-pixel release for the 3D runout engine: the initiation footprint's
        # REAL source area (sum of the vectorized patches, i.e. actual pixel
        # areas -- no 10^4 m^3 floor), turned into a release volume + mean
        # failure depth via the Larsen soil law the engine itself uses. None
        # when nothing detaches (benign scenario).
        source_area = float(sum(p["area_m2"] for p in polygons))
        source_pixels = int(sum(p["pixel_count"] for p in polygons))
        release = None
        if source_area > 0.0:
            volume = LARSEN_SOIL_EPS * source_area ** LARSEN_SOIL_GAMMA
            release = {
                "source_area_m2": source_area,
                "source_pixel_count": source_pixels,
                "pixel_area_m2": float(resolution_m ** 2),
                "volume_m3": volume,
                "mean_depth_m": volume / source_area,
                "scaling": "Larsen2010_soil (V=eps*A^gamma, eps=0.146, gamma=1.332)",
            }
        return {
            "mean_score": stats.mean_score, "p95_score": stats.p95_score, "max_score": stats.max_score,
            "max_score_hotspot_lat": hotspot_lat, "max_score_hotspot_lon": hotspot_lon,
            "pct_pixels_at_or_above_elevated": stats.pct_pixels_at_or_above_elevated,
            "valid_pixel_count": stats.valid_pixel_count, "hotspot_polygons": polygons,
            "footprint_threshold": threshold, "elevated_cutoff": float(cutoffs["elevated"]),
            "release": release,
        }

    result = await asyncio.to_thread(_compute)
    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])
    return {
        "aoi_code": aoi_code,
        "resolution_m": resolution_m,
        "dem_source": ("hma_8m+glo30_void_fallback (live what-if)" if resolution_m <= 15
                       else "glo30_terrain_rasters (live what-if)"),
        **result,
    }
