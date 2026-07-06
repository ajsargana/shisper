"""Orchestrates the dem_hydrology plugin: reprojects the AOI's DEM tile into
its local projected CRS, runs the D8 hydrology algorithms in core.py, writes
raster/vector outputs + a HydrologyMetric row, and publishes
dem.hydrology.completed. This is the plugin's real (non-stub) v1 implementation;
milestone M5 wraps it in the formal AnalysisPlugin contract."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from geoalchemy2.shape import from_shape
from pyproj import Transformer
from rasterio.features import shapes as raster_shapes
from shapely.geometry import LineString, shape as shapely_shape
from shapely.ops import linemerge, unary_union
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.geo import reproject_dem_file
from app.db.models.aoi import AOI
from app.db.models.dem import DEMTile
from app.db.models.metrics import HydrologyMetric
from app.db.models.rasters import RasterProduct
from app.db.models.vectors import VectorFeature
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.types import EventPayload, EventType
from app.ingestion.common import active_aois_for_source
from app.plugins.dem_hydrology.core import (
    buffer_mask_around_point,
    delineate_watershed,
    extract_stream_network,
    flow_accumulation,
    flow_direction_d8,
    hillshade,
    mean_max_slope_near,
    slope_aspect,
    snap_to_stream,
)

PLUGIN_NAME = "dem_hydrology"
PLUGIN_VERSION = "0.1.0"

# Streams need at least this much upstream contributing area to be considered
# a channel rather than diffuse hillslope flow — a common rule-of-thumb order
# of magnitude for 30m DEMs; tune per-AOI later if needed.
STREAM_THRESHOLD_AREA_KM2 = 0.3
NEAR_DAM_BUFFER_PX = 10


def _write_raster(path: Path, array: np.ndarray, transform, crs, dtype: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1],
        count=1, dtype=dtype, crs=crs, transform=transform, nodata=np.nan if dtype == "float64" else None,
    ) as dst:
        dst.write(array.astype(dtype), 1)


def _mask_to_polygon(mask: np.ndarray, transform, src_crs: str):
    geoms = [
        shapely_shape(geom)
        for geom, value in raster_shapes(mask.astype(np.uint8), mask=mask, transform=transform)
        if value == 1
    ]
    if not geoms:
        return None
    return unary_union(geoms)


def _skeleton_to_lines(skeleton: np.ndarray, transform) -> LineString | None:
    """Connects 8-connected skeleton pixels into short line segments, then
    merges contiguous segments into a small set of continuous lines."""
    rows, cols = np.nonzero(skeleton)
    if len(rows) == 0:
        return None
    pixel_set = set(zip(rows.tolist(), cols.tolist()))
    segments = []
    for r, c in pixel_set:
        x0, y0 = transform * (c + 0.5, r + 0.5)
        for dr, dc in ((0, 1), (1, 1), (1, 0), (1, -1)):
            nr, nc = r + dr, c + dc
            if (nr, nc) in pixel_set:
                x1, y1 = transform * (nc + 0.5, nr + 0.5)
                segments.append(LineString([(x0, y0), (x1, y1)]))
    if not segments:
        return None
    merged = linemerge(unary_union(segments))
    return merged


async def run_dem_hydrology(db: AsyncSession, aoi: AOI, dem_tile: DEMTile) -> dict:
    settings = get_settings()
    dst_crs = aoi.config_snapshot["crs_projected"]

    dem, transform, crs, cell_size_m = reproject_dem_file(dem_tile.file_path, dst_crs)
    dem = np.where(dem <= -9999, np.nan, dem)
    fill_value = np.nanmax(dem) + 1  # keeps nodata cells from ever winning steepest-descent
    dem_filled = np.where(np.isnan(dem), fill_value, dem)

    slope_deg, aspect_deg = slope_aspect(dem_filled, cell_size_m)
    hillshade_arr = hillshade(slope_deg, aspect_deg)
    flow_dir = flow_direction_d8(dem_filled)
    accum = flow_accumulation(dem_filled, flow_dir)

    threshold_cells = (STREAM_THRESHOLD_AREA_KM2 * 1_000_000) / (cell_size_m**2)
    stream_mask = extract_stream_network(accum, threshold_cells)

    seed = aoi.config_snapshot["lake_seed_point"]
    to_projected = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    seed_x, seed_y = to_projected.transform(seed["lon"], seed["lat"])
    inv_transform = ~transform
    seed_col, seed_row = inv_transform * (seed_x, seed_y)
    approx_pour_point_rc = (int(round(seed_row)), int(round(seed_col)))
    # The configured lake_seed_point is a hand-placed approximation (see AOI
    # config comments), so snap it onto the actual drainage network rather
    # than computing a near-zero watershed for whatever hillslope pixel it
    # happens to land on.
    pour_point_rc = snap_to_stream(accum, approx_pour_point_rc, search_radius_px=15)

    near_dam_mask = buffer_mask_around_point(dem.shape, pour_point_rc, NEAR_DAM_BUFFER_PX)
    mean_slope, max_slope = mean_max_slope_near(slope_deg, near_dam_mask)

    watershed_mask = delineate_watershed(flow_dir, pour_point_rc)
    watershed_area_m2 = float(watershed_mask.sum() * cell_size_m**2)

    now = datetime.now(timezone.utc)
    out_dir = Path(settings.data_dir) / aoi.code / "dem_hydrology"

    products = {}
    for name, array, dtype in (
        ("dem_slope", slope_deg, "float64"),
        ("dem_aspect", aspect_deg, "float64"),
        ("dem_flow_accum", accum, "float64"),
        ("dem_flow_direction", flow_dir.astype(np.float64), "float64"),
        ("dem_hillshade", hillshade_arr, "float64"),
    ):
        path = out_dir / f"{name}.tif"
        _write_raster(path, array, transform, crs, dtype)
        raster = RasterProduct(
            aoi_id=aoi.id,
            dem_tile_id=dem_tile.id,
            product_type=name,
            file_path=str(path),
            crs=str(crs),
            resolution_m=cell_size_m,
            produced_at=now,
            plugin_name=PLUGIN_NAME,
            plugin_version=PLUGIN_VERSION,
            bbox=dem_tile.bbox,
            metadata_={},
        )
        db.add(raster)
        products[name] = raster
    await db.flush()

    watershed_poly = _mask_to_polygon(watershed_mask, transform, crs)
    vector_ids = {}
    if watershed_poly is not None:
        to_wgs84 = Transformer.from_crs(dst_crs, "EPSG:4326", always_xy=True)
        watershed_wgs84 = _reproject_shapely(watershed_poly, to_wgs84)
        watershed_feature = VectorFeature(
            aoi_id=aoi.id,
            feature_type="watershed_boundary",
            geom=from_shape(watershed_wgs84, srid=4326),
            valid_time=now,
            source_raster_id=products["dem_flow_accum"].id,
            area_m2=watershed_area_m2,
            perimeter_m=watershed_poly.length,
            attributes={"pour_point_rc": list(pour_point_rc)},
            plugin_name=PLUGIN_NAME,
            plugin_version=PLUGIN_VERSION,
        )
        db.add(watershed_feature)
        vector_ids["watershed_boundary"] = watershed_feature

    stream_lines = _skeleton_to_lines(stream_mask, transform)
    if stream_lines is not None:
        to_wgs84 = Transformer.from_crs(dst_crs, "EPSG:4326", always_xy=True)
        stream_wgs84 = _reproject_shapely(stream_lines, to_wgs84)
        stream_feature = VectorFeature(
            aoi_id=aoi.id,
            feature_type="stream_network",
            geom=from_shape(stream_wgs84, srid=4326),
            valid_time=now,
            source_raster_id=products["dem_flow_accum"].id,
            attributes={"threshold_area_km2": STREAM_THRESHOLD_AREA_KM2},
            plugin_name=PLUGIN_NAME,
            plugin_version=PLUGIN_VERSION,
        )
        db.add(stream_feature)
        vector_ids["stream_network"] = stream_feature

    hydrology_metric = HydrologyMetric(
        aoi_id=aoi.id,
        dem_tile_id=dem_tile.id,
        mean_slope_deg=mean_slope,
        max_slope_deg=max_slope,
        watershed_area_m2=watershed_area_m2,
        flow_accumulation_max=float(np.nanmax(accum)),
        computed_at=now,
    )
    db.add(hydrology_metric)
    await db.commit()

    await publish_event(
        db, EventType.DEM_HYDROLOGY_COMPLETED,
        EventPayload(
            aoi_id=aoi.id,
            data={
                "mean_slope_deg": mean_slope,
                "max_slope_deg": max_slope,
                "watershed_area_m2": watershed_area_m2,
            },
        ),
    )

    return {
        "mean_slope_deg": mean_slope,
        "max_slope_deg": max_slope,
        "watershed_area_m2": watershed_area_m2,
        "flow_accumulation_max": float(np.nanmax(accum)),
        "stream_network_found": stream_lines is not None,
    }


def _reproject_shapely(geom, transformer: Transformer):
    from shapely.ops import transform as shapely_transform

    return shapely_transform(lambda x, y, z=None: transformer.transform(x, y), geom)


async def run_dem_hydrology_for_all_active_aois() -> dict[str, dict]:
    """Entry point shared by the admin run-now endpoint. Uses each AOI's most
    recently downloaded DEM tile — run the copernicus-dem admin trigger first
    if no tile exists yet."""
    sessionmaker = get_sessionmaker()
    results: dict[str, dict] = {}
    async with sessionmaker() as db:
        for aoi in await active_aois_for_source(db, "copernicus_dem"):
            latest = await db.execute(
                select(DEMTile).where(DEMTile.aoi_id == aoi.id).order_by(DEMTile.downloaded_at.desc())
            )
            dem_tile = latest.scalars().first()
            if dem_tile is None:
                results[aoi.code] = {"error": "no DEM tile found — run copernicus-dem ingest first"}
                continue
            results[aoi.code] = await run_dem_hydrology(db, aoi, dem_tile)
    return results
