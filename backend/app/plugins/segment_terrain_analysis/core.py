"""Terrain-shape statistics for a linear corridor segment. Reuses
plugins/dem_hydrology/core.py's D8 slope/aspect/flow math directly (imported
by service.py, not duplicated here) and adds the statistics the landslide
corridor spec needs that dem_hydrology doesn't compute: curvature, terrain
roughness, terrain position index, and relative relief."""

import numpy as np
from scipy.ndimage import uniform_filter


def curvature(dem: np.ndarray, cell_size_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Profile and plan curvature via the Zevenbergen & Thorne (1987) 3x3
    quadratic-surface method (the same method GRASS r.slope.aspect and
    ArcGIS's Curvature tool are based on). Sign convention: positive profile
    curvature = convex/accelerating (ridge-like), negative = concave/
    decelerating (valley-like) -- the standard geomorphometric convention.
    Returns (profile_curvature, plan_curvature), both in 1/m."""
    z = np.pad(dem.astype(np.float64), 1, mode="edge")
    z1, z2, z3 = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
    z4, z5, z6 = z[1:-1, :-2], z[1:-1, 1:-1], z[1:-1, 2:]
    z7, z8, z9 = z[2:, :-2], z[2:, 1:-1], z[2:, 2:]

    s = cell_size_m
    fx = (z6 - z4) / (2 * s)
    fy = (z8 - z2) / (2 * s)
    fxx = (z4 - 2 * z5 + z6) / (s**2)
    fyy = (z2 - 2 * z5 + z8) / (s**2)
    fxy = (z3 - z1 - z9 + z7) / (4 * s**2)

    p = fx**2 + fy**2
    with np.errstate(divide="ignore", invalid="ignore"):
        profile = np.where(
            p > 0, -2 * (fxx * fx**2 + 2 * fxy * fx * fy + fyy * fy**2) / p, 0.0
        )
        plan = np.where(
            p > 0, -2 * (fxx * fy**2 - 2 * fxy * fx * fy + fyy * fx**2) / p, 0.0
        )
    return profile, plan


def terrain_roughness_index(dem: np.ndarray) -> np.ndarray:
    """Riley et al. (1999) TRI: sqrt of the sum of squared elevation
    differences between each cell and its 8 immediate neighbors -- a standard
    measure of local terrain heterogeneity used in landslide susceptibility
    studies."""
    dem = dem.astype(np.float64)
    z = np.pad(dem, 1, mode="edge")
    total_sq = np.zeros(dem.shape, dtype=np.float64)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            neighbor = z[1 + dr : 1 + dr + dem.shape[0], 1 + dc : 1 + dc + dem.shape[1]]
            total_sq += (dem - neighbor) ** 2
    return np.sqrt(total_sq)


def terrain_position_index(dem: np.ndarray, window_px: int = 5) -> np.ndarray:
    """Weiss (2001) TPI: a cell's elevation minus the mean elevation of a
    (2*window_px+1)-wide square neighborhood around it. Positive = ridge/
    upper-slope-like; negative = valley/lower-slope-like."""
    size = 2 * window_px + 1
    neighborhood_mean = uniform_filter(dem.astype(np.float64), size=size, mode="nearest")
    return dem - neighborhood_mean


def relative_relief_m(dem: np.ndarray) -> float:
    """Max-min elevation difference across the whole array -- a simple,
    standard measure of a segment's overall vertical relief."""
    finite = dem[np.isfinite(dem)]
    if finite.size == 0:
        return 0.0
    return float(np.max(finite) - np.min(finite))


# Radians; below this, tan(slope) is small enough that TWI blows up toward
# +inf on genuinely flat cells rather than reflecting a real wetness signal.
# ~0.057 degrees -- effectively "flat," not a fitted threshold.
_MIN_SLOPE_RAD_FOR_TWI = 1e-3


def topographic_wetness_index(flow_accum_cells: np.ndarray, slope_deg: np.ndarray, cell_size_m: float) -> np.ndarray:
    """Beven & Kirkby (1979) TWI = ln(upslope contributing area / tan(local
    slope)) -- a terrain-only proxy for where water (and therefore soil
    moisture) accumulates. `flow_accum_cells` is a cell *count* (as returned
    by dem_hydrology.core.flow_accumulation, the same array
    run_segment_terrain_analysis already computes for stream extraction),
    converted to area here via `cell_size_m**2`. Near-flat cells get a
    slope floor (see `_MIN_SLOPE_RAD_FOR_TWI`) rather than producing +inf --
    genuinely undefined there, not a data error, so callers should still
    treat TWI as unavailable for AOIs that are flat everywhere (see
    `service.py`'s handling of the resulting mean)."""
    area_m2 = flow_accum_cells.astype(np.float64) * (cell_size_m**2)
    slope_rad = np.radians(slope_deg.astype(np.float64))
    slope_rad_floored = np.maximum(slope_rad, _MIN_SLOPE_RAD_FOR_TWI)
    return np.log(area_m2 / np.tan(slope_rad_floored))
