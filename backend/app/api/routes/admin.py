from fastapi import APIRouter, HTTPException

from app.api.deps import DbSession
from app.config import get_settings
from app.core.aoi_loader import reload_all_aois
from app.core.corridor_loader import reload_all_corridors
from app.ingestion.cdse_sentinel import ingest_cdse_for_all_active_aois
from app.ingestion.copernicus_dem import fetch_dem_for_all_active_aois
from app.ingestion.earthdata import ingest_earthdata_for_all_active_aois
from app.ingestion.era5 import ingest_era5_for_all_active_aois
from app.ingestion.forest_loss import fetch_forest_loss_for_all_active_aois
from app.ingestion.gem_faults import fetch_faults_for_corridor_code
from app.ingestion.gpm_imerg import ingest_gpm_for_all_active_aois
from app.ingestion.historical_landslides import fetch_historical_landslides_for_corridor_code
from app.ingestion.insar_hyp3 import check_and_process_insar_jobs, submit_insar_job_for_corridor_code
from app.ingestion.land_cover import fetch_land_cover_for_all_active_aois
from app.ingestion.landsat_hls import ingest_landsat_hls_for_all_active_aois
from app.ingestion.lithology import fetch_lithology_for_all_active_aois
from app.ingestion.osm_infrastructure import fetch_infrastructure_for_corridor_code
from app.ingestion.osm_rivers import fetch_rivers_for_corridor_code
from app.ingestion.osm_roads import fetch_roads_for_corridor_code
from app.ingestion.smap import ingest_smap_for_all_active_aois
from app.ingestion.open_meteo import ingest_open_meteo_for_all_active_aois
from app.ingestion.sentinel_stac import ingest_sentinel_stac_for_all_active_aois
from app.ingestion.soilgrids import fetch_soilgrids_for_all_active_aois
from app.ingestion.usgs_earthquake import ingest_usgs_earthquakes_for_all_active_aois
from app.plugins.dem_hydrology.service import run_dem_hydrology_for_all_active_aois
from app.plugins.glof_risk_engine.service import recalc_glof_risk_for_all_active_aois
from app.plugins.hydrology_analysis.service import run_hydrology_analysis_for_all_active_aois
from app.plugins.landslide_hazard_engine.service import (
    recalc_landslide_hazard_for_all_active_corridor_segments,
    recalc_landslide_hazard_forecast_for_all_active_corridor_segments,
)
from app.plugins.rainfall_analysis.service import run_rainfall_analysis_for_all_active_aois
from app.plugins.segment_terrain_analysis.service import run_segment_terrain_for_all_active_aois
from app.plugins.susceptibility_mapping.service import run_susceptibility_for_all_active_segments

router = APIRouter(prefix="/admin", tags=["admin"])

# Every registered ingestion/analysis source is reachable here by the same name
# used in its AOI config `data_sources` key, so a manual trigger and the
# equivalent arq cron job (where one exists) run the exact same code path.
INGEST_RUNNERS = {
    "open-meteo": ingest_open_meteo_for_all_active_aois,
    "usgs": ingest_usgs_earthquakes_for_all_active_aois,
    "copernicus-dem": fetch_dem_for_all_active_aois,
    "dem-hydrology": run_dem_hydrology_for_all_active_aois,
    "sentinel": ingest_sentinel_stac_for_all_active_aois,
    "glof-risk": recalc_glof_risk_for_all_active_aois,
    "cdse": ingest_cdse_for_all_active_aois,
    "earthdata": ingest_earthdata_for_all_active_aois,
    "segment-terrain": run_segment_terrain_for_all_active_aois,
    "rainfall-analysis": run_rainfall_analysis_for_all_active_aois,
    "soilgrids": fetch_soilgrids_for_all_active_aois,
    "gpm": ingest_gpm_for_all_active_aois,
    "era5": ingest_era5_for_all_active_aois,
    "smap": ingest_smap_for_all_active_aois,
    "land-cover": fetch_land_cover_for_all_active_aois,
    "landsat-hls": ingest_landsat_hls_for_all_active_aois,
    "forest-loss": fetch_forest_loss_for_all_active_aois,
    "lithology": fetch_lithology_for_all_active_aois,
    "hydrology-analysis": run_hydrology_analysis_for_all_active_aois,
    "insar-hyp3": check_and_process_insar_jobs,
    "landslide-hazard": recalc_landslide_hazard_for_all_active_corridor_segments,
    "landslide-hazard-forecast": recalc_landslide_hazard_forecast_for_all_active_corridor_segments,
    "susceptibility": run_susceptibility_for_all_active_segments,
}


@router.post("/aois/reload")
async def reload_aois(db: DbSession) -> list[dict]:
    settings = get_settings()
    aois = await reload_all_aois(db, settings.aoi_config_dir)
    return [{"code": a.code, "name": a.name, "config_version": a.config_version} for a in aois]


@router.post("/corridors/reload")
async def reload_corridors(db: DbSession) -> list[dict]:
    settings = get_settings()
    corridors = await reload_all_corridors(db, settings.corridor_config_dir)
    return [
        {
            "code": c.code,
            "name": c.name,
            "total_length_km": c.total_length_km,
            "segment_count": c.source_metadata.get("segment_count"),
            "config_version": c.config_version,
        }
        for c in corridors
    ]


@router.post("/corridors/{code}/rivers/reload")
async def reload_corridor_rivers(code: str) -> dict:
    try:
        return await fetch_rivers_for_corridor_code(code)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/corridors/{code}/infrastructure/reload")
async def reload_corridor_infrastructure(code: str) -> dict:
    try:
        return await fetch_infrastructure_for_corridor_code(code)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/corridors/{code}/historical-landslides/reload")
async def reload_corridor_historical_landslides(code: str) -> dict:
    try:
        return await fetch_historical_landslides_for_corridor_code(code)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/corridors/{code}/faults/reload")
async def reload_corridor_faults(code: str) -> dict:
    try:
        return await fetch_faults_for_corridor_code(code)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/corridors/{code}/roads/reload")
async def reload_corridor_roads(code: str) -> dict:
    try:
        return await fetch_roads_for_corridor_code(code)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/corridors/{code}/insar/submit")
async def submit_corridor_insar_job(code: str) -> dict:
    try:
        return await submit_insar_job_for_corridor_code(code)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/ingest/{source}/run-now")
async def run_ingest_now(source: str) -> dict:
    runner = INGEST_RUNNERS.get(source)
    if runner is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown ingestion source '{source}'. Available: {sorted(INGEST_RUNNERS)}",
        )
    return await runner()
