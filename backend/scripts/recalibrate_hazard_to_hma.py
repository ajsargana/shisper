#!/usr/bin/env python
"""Recompute the corridor's per-segment TerrainMetric and HydrologyAnalysisMetric
from the NASA HMA 8m DEM instead of Copernicus GLO-30 (30m) -- i.e. move the
L2 landslide_hazard_engine's terrain/hydrology inputs onto real 8m data.

All numbers come from the *exact same* core math the live plugins use
(dem_hydrology.core + segment_terrain_analysis.core + hydrology_analysis.core);
only the input DEM differs. Two deliberate deviations from calling the live
service wrappers directly:

  1. segment_terrain_analysis's wrapper publishes SEGMENT_TERRAIN_COMPLETED,
     which cascades a full live re-score (dozens of external API calls) per
     segment -- avoided by computing the identical scalars here, no event.
  2. Both wrappers reproject the DEM with core.geo.reproject_dem_file, which
     passes no nodata. HMA's -9999 voids, on the strongly-rotated HMA->UTM
     regrid, get bilinear-smeared into fake intermediate elevations that slip
     past a `<= -9999` mask and inflate relief/drainage. This script masks
     voids to NaN *before* warping and passes src/dst nodata=NaN, which the
     GLO-30 path never needed (its land tiles carry no -9999 voids).

Terrain thresholds in config are physical bounds (slope 0-45deg, relief
0-300m, TWI 3-12), not resolution-fitted percentiles, so a resolution change
needs no weight/threshold refit -- same physical scale, better measurement.

Idempotent per segment via a JSON checkpoint; prints GLO-30->HMA deltas.
"""

import asyncio
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import rasterio
from geoalchemy2.shape import from_shape, to_shape
from pyproj import Transformer
from rasterio.mask import mask as rasterio_mask
from rasterio.merge import merge as rasterio_merge
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
from shapely.geometry import box, mapping
from shapely.ops import transform as shapely_transform
from sqlalchemy import select

from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.dem import DEMTile
from app.db.models.geology import SoilProperties
from app.db.models.metrics import HydrologyAnalysisMetric, LandCoverMetric, RainfallMetric, TerrainMetric
from app.db.session import get_sessionmaker
from app.ingestion.copernicus_dem import _buffered_bbox
from app.ingestion.hma_dem import NODATA as HMA_NODATA
from app.ingestion.hma_dem import NOMINAL_RESOLUTION_M, SOURCE as HMA_SOURCE
from app.plugins.dem_hydrology.core import (
    extract_stream_network,
    flow_accumulation,
    flow_direction_d8,
    slope_aspect,
)
from app.plugins.hydrology_analysis.core import (
    drainage_density_km_km2,
    flash_flood_susceptibility_index,
    hydrologic_soil_group,
    runoff_curve_number,
    runoff_potential_category,
    toe_erosion_proxy,
)
from app.plugins.hydrology_analysis.service import PLUGIN_NAME as HYDRO_PLUGIN, PLUGIN_VERSION as HYDRO_VERSION
from app.plugins.hydrology_analysis.service import _distance_to_nearest_river_m
from app.plugins.segment_terrain_analysis.core import (
    curvature,
    relative_relief_m,
    terrain_position_index,
    terrain_roughness_index,
    topographic_wetness_index,
)

logger = logging.getLogger("recalibrate_hazard_to_hma")

CKPT = Path(__file__).resolve().parent / "recalibrate_hazard_hma_ckpt.json"
HMA_CACHE = Path("/data/_hma_dem_cache")
TPI_WINDOW_PX = 5
STREAM_THRESHOLD_AREA_KM2 = 0.3


def _hma_tile_index() -> list[tuple[Path, tuple[float, float, float, float]]]:
    idx = []
    for p in sorted(HMA_CACHE.glob("*.tif")):
        with rasterio.open(p) as ds:
            b = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
        idx.append((p, b))
    return idx


def _tiles_for_bbox(idx, bbox) -> list[Path]:
    minx, miny, maxx, maxy = bbox
    return [p for p, (tx0, ty0, tx1, ty1) in idx if not (tx1 < minx or tx0 > maxx or ty1 < miny or ty0 > maxy)]


def _build_hma_clip(aoi: AOI, tile_paths: list[Path]) -> str:
    """Mosaic intersecting HMA tiles, clipped to the segment's buffered bbox
    (in the tiles' own projected CRS).

    Windowed merge: passing `bounds` to rasterio.merge makes it read only the
    small buffered-bbox window from each source tile, so peak memory stays ~the
    clip size. The previous full-tile merge decompressed every intersecting HMA
    8m tile (multi-GB each) into one in-memory mosaic before clipping, which
    exhausted container RAM and wedged the Docker engine on multi-tile segments.
    """
    bbox = _buffered_bbox(aoi, 2.0)  # 4326
    srcs = [rasterio.open(p) for p in tile_paths]
    try:
        hma_crs = srcs[0].crs
        proj_bounds = transform_bounds("EPSG:4326", hma_crs, *bbox)
        mosaic, mtransform = rasterio_merge(srcs, bounds=proj_bounds)
        meta = srcs[0].meta.copy()
        meta.update(driver="GTiff", height=mosaic.shape[1], width=mosaic.shape[2], transform=mtransform)
        out_dir = Path("/data") / aoi.code / "dem"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "hma_8m.tif"
        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(mosaic)
    finally:
        for s in srcs:
            s.close()
    return str(out_path)


def _reproject_dem_nodata_safe(dem_path: str, dst_crs: str) -> tuple[np.ndarray, float]:
    """Nodata-aware reprojection: HMA -9999 voids -> NaN before warping, passed
    as src/dst nodata, so bilinear never smears a void into a fake elevation."""
    with rasterio.open(dem_path) as src:
        arr = src.read(1).astype("float64")
        arr = np.where(arr <= HMA_NODATA + 1.0, np.nan, arr)
        dst_transform, dw, dh = calculate_default_transform(src.crs, dst_crs, src.width, src.height, *src.bounds)
        dst = np.full((dh, dw), np.nan, dtype="float64")
        reproject(
            source=arr, destination=dst,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=dst_transform, dst_crs=dst_crs,
            src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear,
        )
    return dst, abs(dst_transform.a)


def _terrain_and_stream(dem_path: str, dst_crs: str) -> dict:
    """All terrain scalars + the stream mask, from the nodata-safe HMA DEM,
    using the same core math as segment_terrain_analysis / dem_hydrology."""
    dem, cell = _reproject_dem_nodata_safe(dem_path, dst_crs)
    if not np.isfinite(dem).any():
        raise ValueError("HMA clip is all-void for this segment")
    fill = np.nanmax(dem) + 1
    demf = np.where(np.isnan(dem), fill, dem)

    slope_deg, aspect_deg = slope_aspect(demf, cell)
    profile_curv, _ = curvature(demf, cell)
    roughness = terrain_roughness_index(demf)
    tpi = terrain_position_index(demf, window_px=TPI_WINDOW_PX)
    flow_dir = flow_direction_d8(demf)
    accum = flow_accumulation(demf, flow_dir)
    threshold_cells = (STREAM_THRESHOLD_AREA_KM2 * 1_000_000) / (cell**2)
    stream_mask = extract_stream_network(accum, threshold_cells)
    twi = topographic_wetness_index(accum, slope_deg, cell)

    valid = np.isfinite(dem)
    finite_aspect = aspect_deg[valid & np.isfinite(aspect_deg)]
    finite_twi = twi[valid & np.isfinite(twi)]
    return {
        "mean_elevation_m": float(np.mean(dem[valid])),
        "mean_slope_deg": float(np.mean(slope_deg[valid])),
        "max_slope_deg": float(np.max(slope_deg[valid])),
        "mean_aspect_deg": float(np.mean(finite_aspect)) if finite_aspect.size else None,
        "mean_curvature": float(np.mean(profile_curv[valid])),
        "mean_roughness_m": float(np.mean(roughness[valid])),
        "mean_tpi_m": float(np.mean(tpi[valid])),
        "relative_relief_m": relative_relief_m(dem),
        "flow_accumulation_max": float(np.max(accum)),
        "stream_network_present": bool(stream_mask.any()),
        "mean_twi": float(np.mean(finite_twi)) if finite_twi.size else None,
        "cell_size_m": cell,
        "stream_mask": stream_mask,
    }


async def _latest(db, model, aoi_id, order_col):
    return (await db.execute(select(model).where(model.aoi_id == aoi_id).order_by(order_col.desc()).limit(1))).scalar_one_or_none()


def _load_ckpt() -> dict:
    return json.load(open(CKPT, encoding="utf-8")) if CKPT.exists() else {}


def _save_ckpt(d: dict) -> None:
    tmp = CKPT.with_suffix(".json.tmp")
    json.dump(d, open(tmp, "w", encoding="utf-8"), indent=2, default=str)
    tmp.replace(CKPT)


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    idx = _hma_tile_index()
    logger.info("cached HMA tiles: %d", len(idx))
    ckpt = _load_ckpt()
    sm = get_sessionmaker()

    async with sm() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == "thakot_dasu_kkh"))).scalar_one()
        seg_ids = (
            await db.execute(
                select(AOI.id, CorridorSegment.segment_index)
                .join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
                .where(CorridorSegment.corridor_id == corridor.id)
                .order_by(CorridorSegment.segment_index)
            )
        ).all()
    logger.info("segments: %d", len(seg_ids))

    for aoi_id, seg_idx in seg_ids:
        async with sm() as db:
            aoi = (await db.execute(select(AOI).where(AOI.id == aoi_id))).scalar_one()
        if aoi.code in ckpt and ckpt[aoi.code].get("ok"):
            continue
        bbox = _buffered_bbox(aoi, 2.0)
        tiles = _tiles_for_bbox(idx, bbox)
        if not tiles:
            ckpt[aoi.code] = {"ok": False, "reason": "no cached HMA tile intersects segment"}
            _save_ckpt(ckpt)
            logger.warning("%s: no HMA tile", aoi.code)
            continue
        try:
            async with sm() as db:
                aoi = (await db.execute(select(AOI).where(AOI.id == aoi_id))).scalar_one()
                prev = await _latest(db, TerrainMetric, aoi_id, TerrainMetric.computed_at)
                prev_slope = prev.mean_slope_deg if prev else None
                prev_relief = prev.relative_relief_m if prev else None
                prev_hydro = await _latest(db, HydrologyAnalysisMetric, aoi_id, HydrologyAnalysisMetric.computed_at)
                prev_toe = prev_hydro.toe_erosion_proxy if prev_hydro else None
                prev_drain = prev_hydro.drainage_density_km_km2 if prev_hydro else None

                dst_crs = aoi.config_snapshot["crs_projected"]
                dem_path = _build_hma_clip(aoi, tiles)
                sc = _terrain_and_stream(dem_path, dst_crs)

                tile = DEMTile(
                    aoi_id=aoi_id, source=HMA_SOURCE, file_path=dem_path,
                    resolution_m=NOMINAL_RESOLUTION_M, bbox=from_shape(box(*bbox), srid=4326),
                    downloaded_at=datetime.now(timezone.utc),
                )
                db.add(tile)
                await db.flush()

                now = datetime.now(timezone.utc)
                db.add(TerrainMetric(
                    aoi_id=aoi_id, dem_tile_id=tile.id,
                    mean_slope_deg=sc["mean_slope_deg"], max_slope_deg=sc["max_slope_deg"],
                    mean_aspect_deg=sc["mean_aspect_deg"], mean_curvature=sc["mean_curvature"],
                    mean_roughness_m=sc["mean_roughness_m"], mean_tpi_m=sc["mean_tpi_m"],
                    relative_relief_m=sc["relative_relief_m"], flow_accumulation_max=sc["flow_accumulation_max"],
                    stream_network_present=sc["stream_network_present"], mean_twi=sc["mean_twi"],
                    mean_elevation_m=sc["mean_elevation_m"], computed_at=now,
                ))

                # --- hydrology on the same nodata-safe HMA DEM ---
                to_proj = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
                boundary_proj = shapely_transform(lambda x, y, z=None: to_proj.transform(x, y), to_shape(aoi.boundary))
                drainage = drainage_density_km_km2(sc["stream_mask"], sc["cell_size_m"], boundary_proj.area)
                dist_river = await _distance_to_nearest_river_m(db, aoi)
                toe = toe_erosion_proxy(dist_river, sc["mean_slope_deg"]) if dist_river is not None else None

                rainfall = await _latest(db, RainfallMetric, aoi_id, RainfallMetric.computed_at)
                soil = await _latest(db, SoilProperties, aoi_id, SoilProperties.fetched_at)
                land_cover = await _latest(db, LandCoverMetric, aoi_id, LandCoverMetric.fetched_at)
                curve_number = runoff_category = None
                if soil is not None and soil.clay_pct is not None and land_cover is not None:
                    hsg = hydrologic_soil_group(soil.clay_pct)
                    try:
                        curve_number = runoff_curve_number(land_cover.dominant_class_code, hsg)
                        runoff_category = runoff_potential_category(curve_number)
                    except ValueError:
                        pass
                score, conf = flash_flood_susceptibility_index(
                    rainfall_7d_mm=rainfall.rainfall_7d_mm if rainfall else None,
                    drainage_density=drainage, mean_slope_deg=sc["mean_slope_deg"], curve_number=curve_number,
                )
                db.add(HydrologyAnalysisMetric(
                    aoi_id=aoi_id, distance_to_river_m=dist_river, drainage_density_km_km2=drainage,
                    runoff_curve_number=curve_number, runoff_potential_category=runoff_category,
                    toe_erosion_proxy=toe, flash_flood_susceptibility_score=score, confidence_pct=conf,
                    method=f"{HYDRO_PLUGIN}/{HYDRO_VERSION}+hma8m", computed_at=now,
                ))
                await db.commit()

            ckpt[aoi.code] = {
                "ok": True, "seg_index": seg_idx, "cell_size_m": round(sc["cell_size_m"], 2),
                "slope_glo30": prev_slope, "slope_hma": round(sc["mean_slope_deg"], 2),
                "relief_glo30": prev_relief, "relief_hma": round(sc["relative_relief_m"], 1),
                "drain_glo30": prev_drain, "drain_hma": round(drainage, 3),
                "toe_glo30": prev_toe, "toe_hma": round(toe, 4) if toe is not None else None,
            }
            _save_ckpt(ckpt)
            logger.info(
                "%s seg%s cell=%.1fm slope %.1f->%.1f relief %.0f->%.0f toe %.3f->%.3f",
                aoi.code, seg_idx, sc["cell_size_m"], prev_slope or -1, sc["mean_slope_deg"],
                prev_relief or -1, sc["relative_relief_m"], prev_toe or -1, toe or -1,
            )
        except Exception as exc:  # noqa: BLE001
            ckpt[aoi.code] = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
            _save_ckpt(ckpt)
            logger.warning("%s FAILED: %s", aoi.code, exc)

    done = [v for v in ckpt.values() if v.get("ok")]
    logger.info("done: %d/%d segments recomputed on HMA 8m", len(done), len(seg_ids))
    for label, g, h in [("slope", "slope_glo30", "slope_hma"), ("relief", "relief_glo30", "relief_hma"),
                        ("toe", "toe_glo30", "toe_hma"), ("drainage", "drain_glo30", "drain_hma")]:
        d = [v[h] - v[g] for v in done if v.get(g) is not None and v.get(h) is not None]
        if d:
            logger.info("mean %s delta (HMA-GLO30): %+.3f (n=%d)", label, sum(d) / len(d), len(d))


if __name__ == "__main__":
    asyncio.run(main())
