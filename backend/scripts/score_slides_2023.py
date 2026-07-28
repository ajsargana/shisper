#!/usr/bin/env python
"""One-off: score the `landslides2023` shapefile points with the L2 landslide
hazard engine (`landslide_hazard_engine`).

Reuses the exact resimulation factor assembly from
`landslide_hazard_engine.backtest.resimulate_event` and the same
`compute_risk_score` formula -- but evaluates the *point-accurate* dynamic
factors (rainfall, seismic, soil moisture, vegetation, freeze-thaw) at each
landslide's own lat/lon and real date, rather than at a corridor segment's
representative point. The DB-precomputed static layers (terrain, hydrology,
fault distance, historical-density) are necessarily borrowed from the nearest
`thakot_dasu_kkh` corridor segment AOI, because those are only ingested per
segment -- so `distance_to_corridor_km` is reported for every point and only
the handful that sit on the corridor (~0 km) get fully site-specific scores.

Incrementally checkpointed to JSON so a flaky-network run resumes.
"""

import asyncio
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.aoi import AOI
from app.db.session import get_sessionmaker
from app.plugins.glof_risk_engine.core import FactorInput, compute_risk_score
from app.plugins.landslide_hazard_engine.backtest import (
    _historical_insar_deformation,
    _historical_ndvi_bsi_factors,
    _historical_rainfall_factors,
    _historical_seismic_score,
    _historical_soil_moisture,
    _historical_thaw_depth,
)
from app.plugins.landslide_hazard_engine.service import (
    _distance_to_nearest_fault_km,
    _hydrology_factors,
    _terrain_factors,
)

logger = logging.getLogger("score_slides_2023")

CHECKPOINT = Path(__file__).resolve().parent / "score_slides_2023_out.json"
SLIDES = Path(__file__).resolve().parent / "slides.json"


async def _nearest_segment_aoi(db: AsyncSession, lat: float, lon: float) -> tuple[AOI, float]:
    """Nearest thakot_dasu_kkh segment AOI + geodesic distance (km)."""
    from app.db.models.corridor import Corridor, CorridorSegment

    pt = func.ST_SetSRID(func.ST_MakePoint(lon, lat), 4326)
    row = (
        await db.execute(
            select(
                AOI,
                func.ST_DistanceSphere(AOI.centroid, pt),
            )
            .select_from(AOI)
            .join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
            .join(Corridor, Corridor.id == CorridorSegment.corridor_id)
            .where(Corridor.code == "thakot_dasu_kkh")
            .order_by(AOI.centroid.op("<->")(pt))
            .limit(1)
        )
    ).first()
    aoi, dist_m = row
    return aoi, dist_m / 1000.0


async def _historical_density_at_point(db: AsyncSession, aoi_id) -> float:
    from app.db.models.historical_events import HistoricalLandslideEvent

    return float(
        (
            await db.execute(
                select(func.count())
                .select_from(HistoricalLandslideEvent)
                .where(HistoricalLandslideEvent.nearest_segment_aoi_id == aoi_id)
            )
        ).scalar_one()
    )


async def score_point(db: AsyncSession, lat: float, lon: float, event_date: datetime) -> dict:
    aoi, dist_km = await _nearest_segment_aoi(db, lat, lon)
    cfg = aoi.config_snapshot
    if "landslide_hazard_thresholds" not in cfg:
        return {"skipped": True, "reason": "nearest AOI has no landslide config"}

    thresholds = cfg["landslide_hazard_thresholds"]
    weights = cfg["landslide_hazard_weights"]

    # Static layers -- only ingested per corridor segment, so borrowed from the
    # nearest segment AOI (see module docstring).
    terrain = await _terrain_factors(db, aoi.id)
    hydrology = await _hydrology_factors(db, aoi.id)
    fault_km = await _distance_to_nearest_fault_km(db, aoi)
    density = await _historical_density_at_point(db, aoi.id)

    # Dynamic layers -- reconstructed at the landslide's OWN lat/lon and date.
    rainfall = await _historical_rainfall_factors(db, aoi, lat, lon, event_date)
    seismic = await _historical_seismic_score(aoi, lat, lon, event_date)
    soil_moisture, sm_source = await _historical_soil_moisture(lat, lon, event_date)
    thaw_depth, thaw_source, _idx = await _historical_thaw_depth(
        db, aoi, lat, lon, event_date, rainfall, soil_moisture
    )
    ndvi_bsi = await _historical_ndvi_bsi_factors(aoi, lat, lon, event_date)
    insar_value = await _historical_insar_deformation(db, aoi.id, event_date)

    real_values = {
        "slope": (terrain["slope"][0], "borrowed_segment_terrain"),
        "curvature": (terrain["curvature"][0], "borrowed_segment_terrain"),
        "terrain_roughness": (terrain["terrain_roughness"][0], "borrowed_segment_terrain"),
        "relative_relief": (terrain["relative_relief"][0], "borrowed_segment_terrain"),
        "rainfall_7d": (rainfall["rainfall_7d"], "historical_open_meteo_archive"),
        "monthly_rainfall_anomaly": (rainfall["monthly_rainfall_anomaly"], "historical_archive_vs_climatology"),
        "soil_moisture": (soil_moisture, sm_source),
        "vegetation_loss": (ndvi_bsi["vegetation_loss"], "historical_sentinel2_stac"),
        "bare_soil_index": (ndvi_bsi["bare_soil_index"], "historical_sentinel2_stac"),
        "drainage_density": (hydrology["drainage_density"][0], "borrowed_segment_hydrology"),
        "toe_erosion_proxy": (hydrology["toe_erosion_proxy"][0], "borrowed_segment_hydrology"),
        "insar_deformation": (
            (insar_value, "historical_hyp3_backfill") if insar_value is not None else (None, "tier2_not_built")
        ),
        "seismic_activity": (seismic, "historical_usgs_window_query"),
        "distance_to_fault_km": (fault_km, "borrowed_segment_faults"),
        "historical_landslide_density": (density, "nearest_segment_density"),
        "freeze_thaw_frequency": (thaw_depth, thaw_source),
    }

    factors = []
    for name, (raw, source) in real_values.items():
        t = thresholds[name]
        factors.append(
            FactorInput(
                name=name, available=raw is not None, raw_value=raw,
                weight=weights[name], data_source=source, low=t["low"], high=t["high"],
            )
        )

    result = compute_risk_score(factors, cfg["landslide_hazard_level_cutoffs"])
    return {
        "skipped": False,
        "distance_to_corridor_km": round(dist_km, 1),
        "nearest_segment": aoi.code,
        "score": result.overall_score,
        "risk_level": result.risk_level,
        "confidence_pct": result.confidence_pct,
        "flagged_elevated_or_above": result.risk_level in ("elevated", "high", "critical"),
        "factors": [
            {"name": c.name, "available": c.available, "raw_value": c.raw_value,
             "normalized_score": c.normalized_score, "weight": c.weight, "data_source": c.data_source}
            for c in result.contributions
        ],
    }


def _load_ckpt() -> dict:
    if CHECKPOINT.exists():
        return json.load(open(CHECKPOINT, encoding="utf-8"))
    return {}


def _save_ckpt(d: dict) -> None:
    tmp = CHECKPOINT.with_suffix(".json.tmp")
    json.dump(d, open(tmp, "w", encoding="utf-8"), indent=2, default=str)
    tmp.replace(CHECKPOINT)


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    slides = json.load(open(SLIDES, encoding="utf-8"))
    ckpt = _load_ckpt()
    sm = get_sessionmaker()
    for sno, loc, lat, lon, date_iso, reason in slides:
        key = str(sno)
        if key in ckpt:
            continue
        base = {"sno": sno, "location": loc, "lat": lat, "lon": lon, "date": date_iso, "reason": reason}
        if lat == 0 and lon == 0:
            ckpt[key] = {**base, "skipped": True, "reason_skip": "invalid coords (0,0)"}
            _save_ckpt(ckpt); continue
        if not date_iso:
            ckpt[key] = {**base, "skipped": True, "reason_skip": "no parseable date -- dynamic factors need one"}
            _save_ckpt(ckpt); continue
        ed = datetime.fromisoformat(date_iso).replace(tzinfo=timezone.utc)
        try:
            async with sm() as db:
                res = await score_point(db, lat, lon, ed)
            ckpt[key] = {**base, **res}
            logger.info("#%s %s -> %s (%s) d=%.1fkm", sno, loc, res.get("score"), res.get("risk_level"),
                        res.get("distance_to_corridor_km", -1))
        except Exception as exc:  # noqa: BLE001
            ckpt[key] = {**base, "skipped": True, "reason_skip": f"{type(exc).__name__}: {exc}"}
            logger.warning("#%s %s FAILED: %s", sno, loc, exc)
        _save_ckpt(ckpt)
    logger.info("done: %d/%d scored", sum(1 for v in ckpt.values() if not v.get("skipped")), len(slides))


if __name__ == "__main__":
    asyncio.run(main())
