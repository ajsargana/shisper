"""Classical D8 hydrology algorithms implemented directly with numpy/scipy —
no richdem/pysheds dependency (both are effectively unmaintained for modern
Python: richdem has no wheel past cp37 and pins numpy<2; pysheds pulls in a
numba/llvmlite version that doesn't build on Python 3.12). These are the same
textbook algorithms (O'Callaghan & Mark 1984 flow accumulation, Horn 1981
slope/aspect) those libraries implement internally.

Known v1 limitation: flow direction does not fill depressions/pits first
(no Planchon-Darboux / Wang-Liu conditioning), so accumulation can be locally
truncated at unfilled sinks. Acceptable for a GLOF slope-instability / drainage
signal at v1; flag if bit-exact TauDEM-style accumulation is ever required.
"""

import numpy as np

# ESRI-style D8 direction codes and their (row_offset, col_offset).
DIRECTIONS: dict[int, tuple[int, int]] = {
    1: (0, 1),      # E
    2: (1, 1),      # SE
    4: (1, 0),      # S
    8: (1, -1),     # SW
    16: (0, -1),    # W
    32: (-1, -1),   # NW
    64: (-1, 0),    # N
    128: (-1, 1),   # NE
}
_SQRT2 = 2**0.5
_DISTANCES = {1: 1.0, 2: _SQRT2, 4: 1.0, 8: _SQRT2, 16: 1.0, 32: _SQRT2, 64: 1.0, 128: _SQRT2}


def slope_aspect(dem: np.ndarray, cell_size_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Horn's method (as used by ESRI/GDAL/GRASS). Returns (slope_deg, aspect_deg),
    aspect measured clockwise from north, 0-360. Edge pixels are computed with
    'nearest' padding rather than dropped."""
    z = np.pad(dem.astype(np.float64), 1, mode="edge")

    z1, z2, z3 = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
    z4, z6 = z[1:-1, :-2], z[1:-1, 2:]
    z7, z8, z9 = z[2:, :-2], z[2:, 1:-1], z[2:, 2:]

    dz_dx = ((z3 + 2 * z6 + z9) - (z1 + 2 * z4 + z7)) / (8 * cell_size_m)
    dz_dy = ((z7 + 2 * z8 + z9) - (z1 + 2 * z2 + z3)) / (8 * cell_size_m)

    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))

    aspect_deg = 90.0 - np.degrees(np.arctan2(dz_dy, -dz_dx))
    aspect_deg = np.where(aspect_deg < 0, aspect_deg + 360.0, aspect_deg)
    aspect_deg = np.where(aspect_deg > 360.0, aspect_deg - 360.0, aspect_deg)
    # Flat cells have no defined aspect; ESRI convention reports -1, but 0-360
    # is the domain we validate elsewhere, so use NaN and let callers decide.
    aspect_deg = np.where(np.hypot(dz_dx, dz_dy) == 0, np.nan, aspect_deg)

    return slope_deg, aspect_deg


def flow_direction_d8(dem: np.ndarray) -> np.ndarray:
    """For each cell, the D8 code of its steepest downhill neighbor. Cells with
    no lower neighbor (pits, or the DEM edge) get 0 (no outflow)."""
    nrows, ncols = dem.shape
    z = np.pad(dem.astype(np.float64), 1, mode="constant", constant_values=np.inf)
    flow_dir = np.zeros((nrows, ncols), dtype=np.uint8)
    steepest = np.zeros((nrows, ncols), dtype=np.float64)

    for code, (dr, dc) in DIRECTIONS.items():
        neighbor = z[1 + dr : 1 + dr + nrows, 1 + dc : 1 + dc + ncols]
        drop = (dem - neighbor) / _DISTANCES[code]
        better = (drop > steepest) & np.isfinite(neighbor)
        steepest = np.where(better, drop, steepest)
        flow_dir = np.where(better & (drop > 0), code, flow_dir)

    return flow_dir


def flow_accumulation(dem: np.ndarray, flow_dir: np.ndarray) -> np.ndarray:
    """O'Callaghan & Mark (1984): process cells from highest to lowest
    elevation so every upstream contributor is resolved before the cell that
    receives it. Each cell always counts itself (accumulation >= 1)."""
    nrows, ncols = dem.shape
    accum = np.ones((nrows, ncols), dtype=np.float64)
    order = np.argsort(dem.ravel())[::-1]

    flat_flow_dir = flow_dir.ravel()
    flat_accum = accum.ravel()

    for idx in order:
        code = flat_flow_dir[idx]
        if code == 0:
            continue
        dr, dc = DIRECTIONS[int(code)]
        row, col = divmod(int(idx), ncols)
        nr, nc = row + dr, col + dc
        if 0 <= nr < nrows and 0 <= nc < ncols:
            flat_accum[nr * ncols + nc] += flat_accum[idx]

    return accum


def delineate_watershed(flow_dir: np.ndarray, pour_point_rc: tuple[int, int]) -> np.ndarray:
    """Boolean mask of every cell that drains (directly or transitively) into
    `pour_point_rc`, found by reverse BFS over the D8 flow-direction graph."""
    nrows, ncols = flow_dir.shape
    visited = np.zeros((nrows, ncols), dtype=bool)
    pr, pc = pour_point_rc
    if not (0 <= pr < nrows and 0 <= pc < ncols):
        raise ValueError(f"pour point {pour_point_rc} is outside the DEM ({nrows}x{ncols})")

    queue = [(pr, pc)]
    visited[pr, pc] = True
    while queue:
        r, c = queue.pop()
        for code, (dr, dc) in DIRECTIONS.items():
            nr, nc = r - dr, c - dc
            if 0 <= nr < nrows and 0 <= nc < ncols and not visited[nr, nc]:
                if flow_dir[nr, nc] == code:
                    visited[nr, nc] = True
                    queue.append((nr, nc))
    return visited


def extract_stream_network(flow_accum: np.ndarray, threshold_cells: float) -> np.ndarray:
    """Boolean mask of cells whose upstream contributing area exceeds
    `threshold_cells`, then thinned to a 1-pixel-wide skeleton so the result
    vectorizes into a sensible line network rather than solid blobs."""
    from skimage.morphology import skeletonize

    mask = flow_accum >= threshold_cells
    if not mask.any():
        return mask
    return skeletonize(mask)


def hillshade(
    slope_deg: np.ndarray, aspect_deg: np.ndarray, altitude_deg: float = 45.0, azimuth_deg: float = 315.0
) -> np.ndarray:
    """Standard ESRI/GDAL hillshade formula (Horn's method inputs), returned
    as 0-255. Flat cells have no aspect (NaN from slope_aspect); treated as
    aspect=0 since sin(slope)=0 there makes the aspect term vanish anyway."""
    zenith_rad = np.radians(90.0 - altitude_deg)
    azimuth_rad = np.radians(azimuth_deg)
    slope_rad = np.radians(slope_deg)
    aspect_rad = np.radians(np.where(np.isnan(aspect_deg), 0.0, aspect_deg))

    shaded = np.cos(zenith_rad) * np.cos(slope_rad) + np.sin(zenith_rad) * np.sin(slope_rad) * np.cos(
        azimuth_rad - aspect_rad
    )
    return np.clip(shaded, 0.0, 1.0) * 255.0


def mean_max_slope_near(slope_deg: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    values = slope_deg[mask] if mask is not None else slope_deg
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 0.0
    return float(np.mean(values)), float(np.max(values))


def snap_to_stream(
    flow_accum: np.ndarray, approx_rc: tuple[int, int], search_radius_px: int = 15
) -> tuple[int, int]:
    """A hand-placed pour point (e.g. a lake seed coordinate) rarely lands
    exactly on the extracted drainage cell — standard practice is to snap it
    to the highest-accumulation cell within a small search window, rather than
    computing a near-zero watershed for whatever hillslope pixel it landed on."""
    nrows, ncols = flow_accum.shape
    r, c = approx_rc
    r0, r1 = max(0, r - search_radius_px), min(nrows, r + search_radius_px + 1)
    c0, c1 = max(0, c - search_radius_px), min(ncols, c + search_radius_px + 1)
    window = flow_accum[r0:r1, c0:c1]
    local_r, local_c = np.unravel_index(np.argmax(window), window.shape)
    return r0 + int(local_r), c0 + int(local_c)


def buffer_mask_around_point(shape: tuple[int, int], center_rc: tuple[int, int], radius_px: int) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    r, c = center_rc
    mask[
        max(0, r - radius_px) : min(shape[0], r + radius_px + 1),
        max(0, c - radius_px) : min(shape[1], c + radius_px + 1),
    ] = True
    return mask
