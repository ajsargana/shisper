"""Serves raster products (DEM slope/hillshade/flow-accum, etc.) as WGS84 PNGs
so the Cesium viewer can drape them over the globe as ordinary imagery layers
— rasters are stored in each AOI's local projected CRS for accurate area/slope
math, but Cesium's SingleTileImageryProvider needs a plain lon/lat rectangle."""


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
        raise HTTPException(status_code=404, detail=f"no '{product_type}' raster yet for AOI '{aoi.code}'")
    return raster


# Smooth perceptual color ramps (ColorBrewer RdYlGn-9, plus an earth-tone
# NDVI ramp), interpolated per-pixel so the draped rasters read like proper
# cartographic products instead of flat posterized bands.
#
# The susceptibility raster is now terrain-only on a globally-consistent
# 0-100 scale (see susceptibility_mapping.core.terrain_pixel_susceptibility),
# so the ramp spans the full 0-100 and its color stops line up with the
# corridor's risk-level cutoffs (moderate 25, elevated 50, high 75, critical
# 90): steep/concave/wet terrain lands in the reds, gentle valley floor in
# the greens, and identical terrain renders identically in every segment. A
# fixed constant ramp -- never per-image.
_SUSCEPTIBILITY_STOPS = (
    (0.0, (0x1A, 0x98, 0x50)),    # green
    (25.0, (0xA6, 0xD9, 0x6A)),   # moderate cutoff -- yellow-green
    (50.0, (0xFE, 0xE0, 0x8B)),   # elevated cutoff -- pale yellow
    (62.5, (0xFD, 0xAE, 0x61)),   # orange
    (75.0, (0xF4, 0x6D, 0x43)),   # high cutoff -- red-orange
    (90.0, (0xD7, 0x30, 0x27)),   # critical cutoff -- red
    (100.0, (0xA5, 0x00, 0x26)),  # deep red
)
# Low-susceptibility pixels stay fairly transparent (base imagery shows
# through), hot pixels approach opaque -- the risky steep cells pop as
# discrete red strikes instead of the whole segment reading as one slab.
_SUSCEPTIBILITY_ALPHA_STOPS = ((0.0, 80.0), (50.0, 180.0), (100.0, 245.0))

# Classic NDVI look: water blue below zero, bare-soil tan around zero,
# yellow-green to deep green as vegetation density climbs.
_NDVI_STOPS = (
    (-0.5, (0x2C, 0x7B, 0xB6)),
    (-0.05, (0xC9, 0xB8, 0x93)),
    (0.1, (0xE0, 0xD8, 0x9A)),
    (0.25, (0xB5, 0xD9, 0x6A)),
    (0.45, (0x66, 0xBD, 0x63)),
    (0.65, (0x1A, 0x98, 0x50)),
    (0.9, (0x00, 0x52, 0x24)),
)

# Diverging change ramp: vegetation loss in reds, gain in greens, no-change
# nearly transparent so only real change draws the eye.
_NDVI_CHANGE_STOPS = (
    (-0.5, (0xA5, 0x00, 0x26)),
    (-0.25, (0xD7, 0x30, 0x27)),
    (-0.1, (0xF4, 0x6D, 0x43)),
    (0.0, (0xF7, 0xF7, 0xF7)),
    (0.1, (0xA6, 0xD9, 0x6A)),
    (0.25, (0x41, 0xAB, 0x5D)),
    (0.5, (0x00, 0x6D, 0x2C)),
)
_NDVI_CHANGE_ALPHA_STOPS = ((-0.5, 235.0), (-0.05, 90.0), (0.0, 40.0), (0.05, 90.0), (0.5, 235.0))

# Reprojecting at the source raster's native resolution turns a 1-2 km
# segment into a ~40x60 px PNG that Cesium then stretches into a blurry
# smear. We oversample the reprojection so the PNG is high-res, but with
# NEAREST resampling (not cubic/bilinear) so every source pixel stays a
# crisp discrete block -- the per-pixel susceptibility cells read as
# individual hazard "strikes" exactly where the score is high, not averaged
# into a smooth continuous wash that looks like a flat segment fill.
_TARGET_LONG_SIDE_PX = 1280
_MAX_UPSCALE = 8.0


def _reproject_to_wgs84(file_path: str) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    with rasterio.open(file_path) as src:
        band = src.read(1)
        dst_transform, width, height = calculate_default_transform(
            src.crs, "EPSG:4326", src.width, src.height, *src.bounds
        )
        scale = min(_MAX_UPSCALE, max(1.0, _TARGET_LONG_SIDE_PX / max(width, height)))
        if scale > 1.0:
            width = max(1, round(width * scale))
            height = max(1, round(height * scale))
            dst_transform = rasterio.Affine(
                dst_transform.a / scale, dst_transform.b, dst_transform.c,
                dst_transform.d, dst_transform.e / scale, dst_transform.f,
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
            # Nearest (not cubic/bilinear) so the oversampled output keeps
            # every per-pixel score as a crisp discrete block instead of
            # averaging neighbors into a smooth wash. The discrete blocks ARE
            # the per-pixel hazard signal -- smoothing them hid it.
            resampling=Resampling.nearest,
        )
        bounds = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    return dst, bounds


def _encode_rgba_png(rgba: np.ndarray) -> bytes:
    """Avoids a Pillow/matplotlib dependency by using GDAL's own PNG driver."""
    with rasterio.io.MemoryFile() as memfile:
        with memfile.open(
            driver="PNG", height=rgba.shape[1], width=rgba.shape[2], count=4, dtype="uint8"
        ) as dst_ds:
            dst_ds.write(rgba)
        return memfile.read()


def _to_wgs84_grayscale_png(file_path: str) -> tuple[bytes, tuple[float, float, float, float]]:
    """Reprojects a single-band raster to EPSG:4326, normalizes to 0-255, and
    encodes it as an RGBA PNG (alpha=0 wherever the source is nodata/NaN)."""
    dst, bounds = _reproject_to_wgs84(file_path)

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

    return _encode_rgba_png(rgba), bounds


def _make_ramp_renderer(color_stops, alpha_stops=None, default_alpha: int = 200):
    """Builds a renderer that maps raw raster values through a fixed
    (absolute-valued, not percentile-stretched) multi-stop color ramp -- a
    susceptibility 60 or an NDVI 0.4 renders the same color in every AOI
    rather than each PNG re-normalizing to its own local range."""
    xs = [s[0] for s in color_stops]

    def render(file_path: str) -> tuple[bytes, tuple[float, float, float, float]]:
        dst, bounds = _reproject_to_wgs84(file_path)

        valid = np.isfinite(dst)
        if not valid.any():
            raise HTTPException(status_code=422, detail="raster has no valid data to render")

        value = np.clip(np.where(valid, dst, xs[0]), xs[0], xs[-1])
        rgba = np.zeros((4, dst.shape[0], dst.shape[1]), dtype=np.uint8)
        for channel in range(3):
            rgba[channel] = np.interp(value, xs, [s[1][channel] for s in color_stops]).astype(np.uint8)
        if alpha_stops is not None:
            alpha = np.interp(value, [a[0] for a in alpha_stops], [a[1] for a in alpha_stops])
        else:
            alpha = np.full(dst.shape, float(default_alpha))
        rgba[3] = np.where(valid, alpha, 0.0).astype(np.uint8)

        return _encode_rgba_png(rgba), bounds

    return render


_RAMP_RENDERERS = {
    "susceptibility": _make_ramp_renderer(_SUSCEPTIBILITY_STOPS, _SUSCEPTIBILITY_ALPHA_STOPS),
    "ndvi": _make_ramp_renderer(_NDVI_STOPS),
    "ndvi_change": _make_ramp_renderer(_NDVI_CHANGE_STOPS, _NDVI_CHANGE_ALPHA_STOPS),
}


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
    render = _RAMP_RENDERERS.get(product_type, _to_wgs84_grayscale_png)
    png_bytes, _bounds = render(raster.file_path)
    return Response(content=png_bytes, media_type="image/png")
