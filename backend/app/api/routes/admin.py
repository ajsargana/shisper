from fastapi import APIRouter, HTTPException

from app.api.deps import DbSession
from app.config import get_settings
from app.core.aoi_loader import reload_all_aois
from app.ingestion.cdse_sentinel import ingest_cdse_for_all_active_aois
from app.ingestion.copernicus_dem import fetch_dem_for_all_active_aois
from app.ingestion.earthdata import ingest_earthdata_for_all_active_aois
from app.ingestion.open_meteo import ingest_open_meteo_for_all_active_aois
from app.ingestion.sentinel_stac import ingest_sentinel_stac_for_all_active_aois
from app.ingestion.usgs_earthquake import ingest_usgs_earthquakes_for_all_active_aois
from app.plugins.dem_hydrology.service import run_dem_hydrology_for_all_active_aois
from app.plugins.glof_risk_engine.service import recalc_glof_risk_for_all_active_aois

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
}


@router.post("/aois/reload")
async def reload_aois(db: DbSession) -> list[dict]:
    settings = get_settings()
    aois = await reload_all_aois(db, settings.aoi_config_dir)
    return [{"code": a.code, "name": a.name, "config_version": a.config_version} for a in aois]


@router.post("/ingest/{source}/run-now")
async def run_ingest_now(source: str) -> dict:
    runner = INGEST_RUNNERS.get(source)
    if runner is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown ingestion source '{source}'. Available: {sorted(INGEST_RUNNERS)}",
        )
    return await runner()
