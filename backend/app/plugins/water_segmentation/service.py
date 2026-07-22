from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from geoalchemy2.shape import from_shape
from pyproj import Transformer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.geo import lake_window_bbox
from app.core.raster_io import read_window, resample_to_match
from app.db.models.aoi import AOI
from app.db.models.rasters import RasterProduct
from app.db.models.scenes import SatelliteScene
from app.db.models.vectors import VectorFeature
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.registry import on_event
from app.events.types import EventPayload, EventType
from app.plugins.water_segmentation.core import compute_ndwi, polygon_nearest_point, water_mask_otsu

PLUGIN_NAME = "water_segmentation"
PLUGIN_VERSION = "0.1.0"

# Quality gate: if clouds sit directly over the lake, the cloud-masked pixels
# fragment the water polygon into slivers rather than the true lake extent —
# confirmed empirically (two real Shisper Lake scenes with >13% cloud cover in
# the lake window produced a 0.0003-0.18 km^2 "lake", vs 2.9-4.1 km^2 for
# near-cloud-free scenes of the same lake weeks apart — Shisper Lake was the
# platform's original AOI; these figures are pending re-measurement against
# Badsawat Lake). Better to skip the reading than feed a fragment into
# lake_metrics' change-rate calculations.
MAX_CLOUD_FRACTION_FOR_LAKE = 0.10
MIN_PLAUSIBLE_LAKE_AREA_M2 = 20_000


def _align(*arrays: np.ndarray) -> list[np.ndarray]:
    """Sentinel-2 bands share a grid, but independent windowed reads can differ
    by a pixel at the edges due to rounding — crop to the common shape."""
    min_h = min(a.shape[0] for a in arrays)
    min_w = min(a.shape[1] for a in arrays)
    return [a[:min_h, :min_w] for a in arrays]


def _write_raster(path: Path, array: np.ndarray, transform, crs, dtype: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1],
        count=1, dtype=dtype, crs=crs, transform=transform,
    ) as dst:
        dst.write(array.astype(dtype), 1)


async def run_water_segmentation(
    db: AsyncSession, aoi: AOI, scene: SatelliteScene, cloud_mask_raster: RasterProduct
) -> tuple[RasterProduct, VectorFeature | None]:
    settings = get_settings()
    assets = scene.metadata_["assets"]
    bbox = lake_window_bbox(aoi)

    green, transform, crs = read_window(assets["green"], bbox)
    nir, _, _ = read_window(assets["nir"], bbox)
    green, nir = _align(green, nir)  # both 10m bands; only fixes off-by-one rounding

    with rasterio.open(cloud_mask_raster.file_path) as src:
        cloud_mask_native = src.read(1).astype(bool)
        cloud_mask_transform = src.transform
        cloud_mask_crs = str(src.crs)
    # cloud_mask.tif is native 20m (Sentinel-2 SCL) while green/nir are 10m —
    # resample onto green/nir's exact grid rather than index-cropping arrays
    # from two different resolutions (see resample_to_match's docstring).
    cloud_mask = resample_to_match(
        cloud_mask_native.astype(np.uint8), cloud_mask_transform, cloud_mask_crs,
        green.shape, transform, crs, categorical=True,
    ).astype(bool)

    ndwi = compute_ndwi(green, nir)
    water_mask, threshold = water_mask_otsu(ndwi, valid_mask=~cloud_mask)

    window_cloud_fraction = float(cloud_mask.mean())
    seed = aoi.config_snapshot["lake_seed_point"]
    to_native = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    seed_xy = to_native.transform(seed["lon"], seed["lat"])
    lake_polygon = polygon_nearest_point(water_mask, transform, seed_xy)

    if window_cloud_fraction > MAX_CLOUD_FRACTION_FOR_LAKE:
        lake_polygon = None  # cloud over the lake fragments the polygon rather than shrinking it cleanly
    elif lake_polygon is not None and lake_polygon.area < MIN_PLAUSIBLE_LAKE_AREA_M2:
        lake_polygon = None

    now = datetime.now(timezone.utc)
    out_dir = Path(settings.data_dir) / aoi.code / "sentinel2" / scene.scene_id

    _write_raster(out_dir / "ndwi.tif", ndwi, transform, crs, "float64")
    ndwi_raster = RasterProduct(
        aoi_id=aoi.id, scene_id=scene.id, product_type="ndwi",
        file_path=str(out_dir / "ndwi.tif"), crs=crs, resolution_m=abs(transform.a),
        produced_at=now, plugin_name=PLUGIN_NAME, plugin_version=PLUGIN_VERSION,
        bbox=scene.footprint, metadata_={"otsu_threshold": threshold, "cloud_fraction": window_cloud_fraction},
    )
    db.add(ndwi_raster)

    _write_raster(out_dir / "water_mask.tif", water_mask, transform, crs, "uint8")
    water_mask_raster = RasterProduct(
        aoi_id=aoi.id, scene_id=scene.id, product_type="water_mask",
        file_path=str(out_dir / "water_mask.tif"), crs=crs, resolution_m=abs(transform.a),
        produced_at=now, plugin_name=PLUGIN_NAME, plugin_version=PLUGIN_VERSION,
        bbox=scene.footprint, metadata_={"otsu_threshold": threshold, "cloud_fraction": window_cloud_fraction},
    )
    db.add(water_mask_raster)
    await db.flush()

    lake_feature = None
    if lake_polygon is not None:
        to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        from shapely.ops import transform as shapely_transform

        lake_wgs84 = shapely_transform(lambda x, y, z=None: to_wgs84.transform(x, y), lake_polygon)
        lake_feature = VectorFeature(
            aoi_id=aoi.id,
            feature_type="lake_extent",
            geom=from_shape(lake_wgs84, srid=4326),
            valid_time=scene.acquired_at,
            source_raster_id=water_mask_raster.id,
            area_m2=lake_polygon.area,
            perimeter_m=lake_polygon.length,
            attributes={"otsu_threshold": threshold, "scene_id": scene.scene_id},
            plugin_name=PLUGIN_NAME,
            plugin_version=PLUGIN_VERSION,
        )
        db.add(lake_feature)

    await db.commit()
    await db.refresh(water_mask_raster)
    if lake_feature is not None:
        await db.refresh(lake_feature)
    return water_mask_raster, lake_feature


@on_event(EventType.RASTER_CLOUD_MASK_COMPLETED)
async def handle_cloud_mask_completed(ctx, event_id: str, aoi_id: str, occurred_at: str, data: dict) -> None:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        aoi = (await db.execute(select(AOI).where(AOI.id == aoi_id))).scalar_one()
        scene = (
            await db.execute(
                select(SatelliteScene).where(SatelliteScene.scene_id == data["scene_id"], SatelliteScene.aoi_id == aoi_id)
            )
        ).scalar_one()
        cloud_mask_raster = (
            await db.execute(select(RasterProduct).where(RasterProduct.id == data["cloud_mask_raster_id"]))
        ).scalar_one()

        water_mask_raster, lake_feature = await run_water_segmentation(db, aoi, scene, cloud_mask_raster)

        if lake_feature is not None:
            await publish_event(
                db, EventType.RASTER_WATER_SEGMENTATION_COMPLETED,
                EventPayload(
                    aoi_id=aoi.id,
                    data={
                        "scene_id": scene.scene_id,
                        "water_mask_raster_id": str(water_mask_raster.id),
                        "lake_extent_feature_id": str(lake_feature.id),
                    },
                ),
            )
