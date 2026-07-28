#!/usr/bin/env python
"""Truly-matched GLO-30 baseline for the DEM-isolation comparison.

Only the DEM changed between the HMA-8m run and this baseline, so this script
does NOT re-fetch any dynamic factor (rainfall/ERA5-thaw/SMAP-soil/USGS-seismic/
Sentinel-NDVI/Hansen-forest/GLiM-lithology). It reads the finished HMA-8m rows
(kkh172_hma_rows_rain_on_snow.json, 172 points, all 22 factors) and, per point,
recomputes ONLY the 8 DEM-derived factors from Copernicus GLO-30:

    slope, curvature, terrain_roughness, relative_relief, twi,   (terrain)
    drainage_density,                                            (hydrology)
    toe_erosion_proxy,          (needs GLO slope + nearest river, DB-only)
    slope_stability_factor      (needs GLO slope + stored thaw + stored soil;
                                 SoilGrids texture only, no flaky external fetch)

every other factor is carried over verbatim from the HMA row. The result differs
from kkh172_hma_rows ONLY through the DEM, so an AUC/weights comparison isolates
the DEM effect cleanly -- and it costs one GLO-30 DEM download + local terrain/
hydro compute per point, not the full network-heavy re-extraction.

Resumable: each row appended to kkh172_glo_swap_rows.jsonl; a re-run skips
point_ids already present.
"""

import asyncio
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shapely.geometry import Point

from app.db.session import get_sessionmaker
from app.ingestion.copernicus_dem import fetch_dem_for_aoi
from app.plugins.hydrology_analysis.core import toe_erosion_proxy
from app.plugins.hydrology_analysis.service import run_hydrology_analysis
from app.plugins.landslide_hazard_engine.service import _hydrology_factors, _terrain_factors
from app.plugins.landslide_hazard_engine.thaw_depth import historical_slope_stability_factor
from app.plugins.segment_terrain_analysis.service import run_segment_terrain_analysis
from scripts.landslide_training.aoi_provisioning import create_training_aoi
from scripts.landslide_training.feature_extraction import _faults_roads_and_rivers_in_bbox
from scripts.landslide_training.sampling import _nearest_distance_km

logger = logging.getLogger("matched_glo_terrain_swap")

OUT = Path(__file__).resolve().parent / "landslide_training" / "output"
HMA_ROWS = OUT / "kkh172_hma_rows_rain_on_snow.json"
GLO_ROWS = OUT / "kkh172_glo_swap_rows.jsonl"
RUN_ID = "kkh172_glo_swap"
LOCAL_BBOX_DEG = 0.5

DEM_DERIVED = (
    "slope", "curvature", "terrain_roughness", "relative_relief", "twi",
    "drainage_density", "toe_erosion_proxy", "slope_stability_factor",
)


def _utm_epsg(lat: float, lon: float) -> str:
    zone = int((lon + 180) / 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def _done_ids() -> set[str]:
    if not GLO_ROWS.exists():
        return set()
    return {json.loads(l)["point_id"] for l in GLO_ROWS.read_text(encoding="utf-8").splitlines() if l.strip()}


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    hma = json.loads(HMA_ROWS.read_text(encoding="utf-8"))
    done = _done_ids()
    sm = get_sessionmaker()
    logger.info("%d HMA rows; %d already GLO-swapped", len(hma), len(done))

    for idx, row in enumerate(hma):
        pid = row["point_id"]
        if pid in done:
            continue
        lat, lon = row["lat"], row["lon"]
        local_bbox = (lon - LOCAL_BBOX_DEG, lat - LOCAL_BBOX_DEG, lon + LOCAL_BBOX_DEG, lat + LOCAL_BBOX_DEG)
        try:
            async with sm() as db:
                aoi = await create_training_aoi(db, RUN_ID, row["label"], idx, lat, lon, _utm_epsg(lat, lon))
                # --- GLO-30 DEM -> terrain + hydrology (no dynamic fetches) ---
                dem_tile = await fetch_dem_for_aoi(db, aoi)
                await run_segment_terrain_analysis(db, aoi, dem_tile)
                try:
                    await run_hydrology_analysis(db, aoi)
                except Exception:  # noqa: BLE001
                    logger.warning("hydrology failed for %s", pid, exc_info=True)
                terrain = await _terrain_factors(db, aoi.id)
                hydrology = await _hydrology_factors(db, aoi.id)

                glo_slope = terrain["slope"][0]
                # toe_erosion: GLO slope + nearest river (DB geoms only)
                _f, _r, rivers = await _faults_roads_and_rivers_in_bbox(db, local_bbox)
                river_km = _nearest_distance_km(Point(lon, lat), rivers, _utm_epsg(lat, lon))
                toe = (
                    toe_erosion_proxy(river_km * 1000.0, glo_slope)
                    if river_km is not None and glo_slope is not None else None
                )
                # slope_stability: GLO slope + stored thaw/soil (SoilGrids texture only)
                depth_m = row.get("freeze_thaw_frequency")
                soil_moist = row.get("soil_moisture")
                slope_stab, _src = await historical_slope_stability_factor(db, aoi, glo_slope, depth_m, soil_moist)

            new_dem = {
                "slope": glo_slope,
                "curvature": terrain["curvature"][0],
                "terrain_roughness": terrain["terrain_roughness"][0],
                "relative_relief": terrain["relative_relief"][0],
                "twi": terrain["twi"][0],
                "drainage_density": hydrology["drainage_density"][0],
                "toe_erosion_proxy": toe,
                "slope_stability_factor": slope_stab,
            }
            out = {**row, **new_dem, "dem_source": "glo30_swapped"}
            with GLO_ROWS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(out, default=str) + "\n")
            logger.info("[%d/%d] %s: HMA slope=%.1f -> GLO slope=%.1f  toe=%s stab=%s",
                        idx + 1, len(hma), pid, row.get("slope") or -1, glo_slope or -1,
                        None if toe is None else round(toe, 3),
                        None if slope_stab is None else round(slope_stab, 3))
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s FAILED: %s", pid, exc, exc_info=True)

    logger.info("GLO swap done: %d rows in %s", len(_done_ids()), GLO_ROWS)


if __name__ == "__main__":
    asyncio.run(main())
