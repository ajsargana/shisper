"""Shared helper for reading a small AOI-sized window out of a (possibly
remote, e.g. a Sentinel-2 COG on S3) raster without downloading the whole
scene — GDAL's /vsicurl+HTTP range-request support means rasterio.open()
works transparently on both local paths and https:// URLs."""

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds


def read_window(url_or_path: str, bbox_4326: tuple[float, float, float, float]) -> tuple[np.ndarray, object, str]:
    """Returns (array, window_transform, crs_str) for the AOI bbox, in the
    source raster's native CRS/resolution."""
    with rasterio.open(url_or_path) as src:
        bbox_native = transform_bounds("EPSG:4326", src.crs, *bbox_4326)
        window = from_bounds(*bbox_native, transform=src.transform)
        window = window.round_offsets().round_lengths()
        array = src.read(1, window=window)
        window_transform = rasterio.windows.transform(window, src.transform)
        return array, window_transform, str(src.crs)


def resample_to_match(
    array: np.ndarray, src_transform, src_crs,
    dst_shape: tuple[int, int], dst_transform, dst_crs,
    categorical: bool = True,
) -> np.ndarray:
    """Resamples `array` onto a different pixel grid (shape/transform/crs).
    Needed because Sentinel-2's SCL band is native 20m while the optical bands
    used for NDWI (green/nir) are 10m — naively index-cropping arrays from two
    different resolutions silently misaligns them rather than raising an
    error, which is exactly the kind of bug that produces a plausible-looking
    but wrong lake polygon. `categorical=True` uses nearest-neighbor
    resampling, appropriate for a boolean/class mask rather than a continuous
    value like reflectance."""
    dst = np.zeros(dst_shape, dtype=array.dtype)
    reproject(
        source=array,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.nearest if categorical else Resampling.bilinear,
    )
    return dst
