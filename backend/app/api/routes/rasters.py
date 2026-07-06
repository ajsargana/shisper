"""Serves raster products (DEM slope/hillshade/flow-accum, etc.) as WGS84 PNGs
so the Cesium viewer can drape them over the globe as ordinary imagery layers
— rasters are stored in each AOI's local projected CRS for accurate area/slope
math, but Cesium's SingleTileImageryProvider needs a plain lon/lat rectangle."""

import io

import numpy as np
import rasterio
from fastapi import APIRouter, HTTPException, Response
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
from sqlalchemy import select

from app.api.deps import DbSession
from app.db.models.aoi import AOI
from app.db.models.rasters import RASTER_PRODUCT_TYPES, RasterProduct

router = APIRouter(prefix="/aois/{code}/raster", tags=["rasters"])


async def _get_aoi(db, code: str) -> AOI:
    aoi = (await db.execute(select(AOI).where(AOI.code == code))).scalar_one_or_none()
    if aoi is None:
        raise HTTPException(status_code=404, detail=f"AOI '{code}' not found")
    return aoi


async def _latest_raster(db, aoi: AOI, product_type: str) -> RasterProduct:
    if product_type not in RASTER_PRODUCT_TYPES:
        raise HTTPException(status_code=400, detail=f"unknown product_type '{product_type}'")
    raster = (
        await db.execute(
            select(RasterProduct)
            .where(RasterProduct.aoi_id == aoi.id, RasterProduct.product_type == product_type)
            .order_by(RasterProduct.produced_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if raster is None:
        raise HTTPException(status_code=404, detail=f"no '{product_type}' raster yet for AOI '{code}'")
    return raster


def _to_wgs84_grayscale_png(file_path: str) -> tuple[bytes, tuple[float, float, float, float]]:
    """Reprojects a single-band raster to EPSG:4326, normalizes to 0-255, and
    encodes it as an RGBA PNG (alpha=0 wherever the source is nodata/NaN) —
    avoiding a Pillow/matplotlib dependency by using GDAL's own PNG driver."""
    with rasterio.open(file_path) as src:
        band = src.read(1)
        dst_transform, width, height = calculate_default_transform(
            src.crs, "EPSG:4326", src.width, src.height, *src.bounds
        )
        dst = np.full((height, width), np.nan, dtype=np.float64)
        reproject(
            source=band,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            src_nodata=src.nodata,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        bounds = transform_bounds(src.crs, "EPSG:4326", *src.bounds)

    valid = np.isfinite(dst)
    if not valid.any():
        raise HTTPException(status_code=422, detail="raster has no valid data to render")

    lo, hi = np.percentile(dst[valid], [2, 98])
    if hi <= lo:
        hi = lo + 1.0
    normalized = np.clip((dst - lo) / (hi - lo), 0.0, 1.0)
    gray = (normalized * 255.0).astype(np.uint8)

    rgba = np.zeros((4, dst.shape[0], dst.shape[1]), dtype=np.uint8)
    rgba[0] = gray
    rgba[1] = gray
    rgba[2] = gray
    rgba[3] = np.where(valid, 200, 0).astype(np.uint8)  # slightly transparent so terrain/imagery show through

    with rasterio.io.MemoryFile() as memfile:
        with memfile.open(
            driver="PNG", height=rgba.shape[1], width=rgba.shape[2], count=4, dtype="uint8"
        ) as dst_ds:
            dst_ds.write(rgba)
        png_bytes = memfile.read()

    return png_bytes, bounds


@router.get("/{product_type}")
async def raster_meta(product_type: str, code: str, db: DbSession) -> dict:
    aoi = await _get_aoi(db, code)
    raster = await _latest_raster(db, aoi, product_type)
    with rasterio.open(raster.file_path) as src:
        west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    return {
        "product_type": raster.product_type,
        "produced_at": raster.produced_at.isoformat(),
        "resolution_m": raster.resolution_m,
        "plugin_name": raster.plugin_name,
        "bounds": {"west": west, "south": south, "east": east, "north": north},
        "image_url": f"/aois/{code}/raster/{product_type}/image.png",
    }


@router.get("/{product_type}/image.png")
async def raster_image(product_type: str, code: str, db: DbSession) -> Response:
    aoi = await _get_aoi(db, code)
    raster = await _latest_raster(db, aoi, product_type)
    png_bytes, _bounds = _to_wgs84_grayscale_png(raster.file_path)
    return Response(content=png_bytes, media_type="image/png")
