"""NDVI change detection: pixel-wise difference between two NDVI rasters
from the same AOI at different times, classified into loss/gain/no-change.
Unlike change_detection's boolean water/snow mask diff, NDVI is continuous,
so a threshold is needed to separate a real vegetation-loss/gain signal from
noise/seasonal variation. Vegetation loss is a landslide susceptibility
input (bare-soil exposure often precedes or follows slope failure)."""

import numpy as np

NO_CHANGE, GAIN, LOSS = 0, 1, 2

# NDVI difference threshold for "meaningful" change -- a commonly used
# order-of-magnitude threshold in the remote-sensing literature for
# single-date-pair NDVI differencing (the exact optimal value is
# sensor/scene-dependent). A disclosed v1 default, not a fabricated
# precision -- revisit once real change events accumulate for this corridor.
NDVI_CHANGE_THRESHOLD = 0.15


def ndvi_difference(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    if previous.shape != current.shape:
        raise ValueError(f"NDVI raster shapes differ: {previous.shape} vs {current.shape}")
    return current.astype(np.float64) - previous.astype(np.float64)


def classify_change(diff: np.ndarray, threshold: float = NDVI_CHANGE_THRESHOLD) -> np.ndarray:
    change = np.full(diff.shape, NO_CHANGE, dtype=np.uint8)
    change[diff <= -threshold] = LOSS
    change[diff >= threshold] = GAIN
    return change


def change_summary(diff: np.ndarray, change: np.ndarray, cell_area_m2: float) -> dict:
    valid = np.isfinite(diff)
    summary = {
        "mean_ndvi_change": float(np.mean(diff[valid])) if valid.any() else 0.0,
        # Display-only hotspot context (not fed into the hazard engine's
        # weighted score, which stays on the mean) -- the most negative real
        # pixel value, since this factor is inverted (more negative = more
        # loss = more hazard), so "worst point" is the minimum, not the max.
        "min_ndvi_change": float(np.min(diff[valid])) if valid.any() else 0.0,
        "vegetation_loss_area_m2": float((change == LOSS).sum() * cell_area_m2),
        "vegetation_gain_area_m2": float((change == GAIN).sum() * cell_area_m2),
    }
    if valid.any():
        # Real pixel location of min_ndvi_change, as (row, col) -- kept CRS-
        # agnostic here (this module is pure numpy math, no rasterio/pyproj
        # imports) since the caller already has the raster's transform/crs
        # in scope to convert to a real lon/lat.
        masked_for_argmin = np.where(valid, diff, np.inf)
        row, col = np.unravel_index(np.argmin(masked_for_argmin), diff.shape)
        summary["min_ndvi_change_pixel"] = (int(row), int(col))
    else:
        summary["min_ndvi_change_pixel"] = None
    return summary
