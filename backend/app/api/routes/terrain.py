"""Serves DEM heightmaps as uniform square-cell grids in a projected CRS, for
the 3D terrain/simulation viewer. The viewer needs metric, axis-aligned cells
(flow physics runs on this grid), which is exactly what the draped-PNG raster
routes don't provide — those stay in EPSG:4326 for Cesium.

DEM source selection: if the locally cached NASA HMA 8 m mosaics
(_hma_dem_cache/, stereo-derived, real ~8 m content) fully cover the requested
footprint they are used; otherwise the AOI's registered Copernicus GLO-30 tile.
The two live in different vertical datums (ellipsoid vs geoid), which is fine
here because a terrain is always built from a single source and only relative
heights matter for rendering and flow routing.

Endpoints (same response shapes for both):
  GET /aois/{code}/terrain/meta            GET /corridors/{code}/terrain/meta
  GET /aois/{code}/terrain/heights.bin     GET /corridors/{code}/terrain/heights.bin
Heights are Float32 little-endian, row-major, row 0 = north. The corridor
variant covers the union of all its segments' buffered footprints in one grid.
"""

import json
from pathlib import Path

import numpy as np
import rasterio
from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import FileResponse
from geoalchemy2.shape import to_shape
from rasterio.warp import Resampling, reproject, transform as warp_transform, transform_bounds
from sqlalchemy import select

from app.api.deps import DbSession
from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.dem import DEMTile
from app.db.models.rasters import RasterProduct

router = APIRouter(tags=["terrain"])

_MAX_GRID = 1024
_DEFAULT_GRID = 512

# Built grids are small (≤ a few MB) but cost seconds to assemble from the
# 200-350MB HMA COGs; meta + heights.bin both need the same grid, so keep a
# handful around. Keyed by source paths + size, so a re-ingested DEM (new
# file path timestamps don't change) at worst serves one stale debug view.
_GRID_CACHE: dict = {}
_GRID_CACHE_MAX = 8


# ---------------------------------------------------------------------------
# HMA 8 m mosaic discovery
# ---------------------------------------------------------------------------
_hma_bounds_cache: dict[str, tuple] = {}


def _hma_tiles() -> list[tuple[str, tuple]]:
    """(path, wgs84_bounds) for every cached HMA mosaic tile."""
    cache_dir = Path(get_settings().data_dir) / "_hma_dem_cache"
    tiles = []
    if not cache_dir.is_dir():
        return tiles
    for p in sorted(cache_dir.glob("*.tif")):
        key = str(p)
        if key not in _hma_bounds_cache:
            try:
                with rasterio.open(p) as src:
                    _hma_bounds_cache[key] = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
            except rasterio.errors.RasterioIOError:
                continue
        tiles.append((key, _hma_bounds_cache[key]))
    return tiles


def _hma_covering(bbox: tuple[float, float, float, float]) -> list[str] | None:
    """Paths of HMA tiles that jointly cover `bbox`, or None if coverage is
    incomplete. Coverage is checked on a 5x5 point lattice — tiles are
    axis-aligned rectangles with overlapping edges, so a lattice test is
    reliable at these extents."""
    tiles = _hma_tiles()
    if not tiles:
        return None
    w, s, e, n = bbox
    used: set[str] = set()
    for iy in range(5):
        lat = s + (n - s) * iy / 4
        for ix in range(5):
            lon = w + (e - w) * ix / 4
            hit = None
            for path, (tw, ts, te, tn) in tiles:
                if tw <= lon <= te and ts <= lat <= tn:
                    hit = path
                    break
            if hit is None:
                return None
            used.add(hit)
    return sorted(used)


# ---------------------------------------------------------------------------
# Grid building
# ---------------------------------------------------------------------------
def _dilate_fill(grid: np.ndarray, max_passes: int) -> np.ndarray:
    """Fills NaN cells with the mean of their valid 4-neighbours, one ring per
    pass. May leave NaNs if a void is wider than 2*max_passes cells."""
    for _ in range(max_passes):
        nan_mask = np.isnan(grid)
        if not nan_mask.any():
            break
        acc = np.zeros_like(grid)
        cnt = np.zeros_like(grid)
        for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            neighbour = np.roll(grid, shift, axis=axis)
            # np.roll wraps around; kill the wrapped edge row/column.
            if axis == 0:
                neighbour[0 if shift == 1 else -1, :] = np.nan
            else:
                neighbour[:, 0 if shift == 1 else -1] = np.nan
            ok = np.isfinite(neighbour)
            acc[ok] += neighbour[ok]
            cnt[ok] += 1
        fillable = nan_mask & (cnt > 0)
        grid[fillable] = acc[fillable] / cnt[fillable]
    return grid


def _block_nanmean(grid: np.ndarray, f: int) -> np.ndarray:
    h, w = grid.shape
    ph, pw = (-h) % f, (-w) % f
    padded = np.pad(grid, ((0, ph), (0, pw)), constant_values=np.nan)
    blocks = padded.reshape(padded.shape[0] // f, f, padded.shape[1] // f, f)
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.nanmean(blocks, axis=3), axis=1)


def _bilinear_upsample(small: np.ndarray, f: int, H: int, W: int) -> np.ndarray:
    hs, ws = small.shape
    r = np.clip((np.arange(H) + 0.5) / f - 0.5, 0, hs - 1)
    c = np.clip((np.arange(W) + 0.5) / f - 0.5, 0, ws - 1)
    r0 = np.floor(r).astype(int)
    c0 = np.floor(c).astype(int)
    r1 = np.minimum(r0 + 1, hs - 1)
    c1 = np.minimum(c0 + 1, ws - 1)
    fr = (r - r0)[:, None]
    fc = (c - c0)[None, :]
    return (
        small[np.ix_(r0, c0)] * (1 - fr) * (1 - fc) + small[np.ix_(r0, c1)] * (1 - fr) * fc
        + small[np.ix_(r1, c0)] * fr * (1 - fc) + small[np.ix_(r1, c1)] * fr * fc
    )


def _fill_voids(grid: np.ndarray) -> np.ndarray:
    """Void filling for stereo-DEM gaps (the HMA mosaic has no data over
    water — the Indus itself is one long void). Narrow gaps close by
    neighbour dilation; anything wider is filled from a recursively-filled
    4x-coarser copy upsampled bilinearly (a blocky repeat-upsample here
    rendered as stair-stepped wall columns), then relaxed so seams blend.
    Never falls back to a constant — that carved slot-canyon artifacts
    along the river in the first corridor build."""
    grid = _dilate_fill(grid, 32)
    if not np.isnan(grid).any():
        return grid
    hole = np.isnan(grid)
    coarse = _block_nanmean(grid, 4)
    if np.isnan(coarse).all():
        grid[hole] = 0.0
        return grid
    coarse = _fill_voids(coarse)
    up = _bilinear_upsample(coarse, 4, grid.shape[0], grid.shape[1])
    grid[hole] = up[hole]
    for _ in range(16):   # Jacobi relaxation on the pasted cells only
        smooth = (
            np.roll(grid, 1, 0) + np.roll(grid, -1, 0) + np.roll(grid, 1, 1) + np.roll(grid, -1, 1)
        ) / 4.0
        grid[hole] = smooth[hole]
    return grid


def _despike(grid: np.ndarray, cell_m: float, iterations: int = 3) -> np.ndarray:
    """Stereo-DEM blunder filter: replaces cells deviating implausibly from
    their 3x3 median (needle towers/pits; the corridor build had spikes up to
    2.5 km). Threshold scales with cell size so real sharp ridgelines — which
    a 3x3 median tracks — survive."""
    threshold = max(120.0, 2.5 * cell_m)
    for _ in range(iterations):
        stack = np.stack([
            np.roll(np.roll(grid, dy, 0), dx, 1)
            for dy in (-1, 0, 1) for dx in (-1, 0, 1)
        ])
        med = np.median(stack, axis=0)
        spikes = np.abs(grid - med) > threshold
        if not spikes.any():
            break
        grid[spikes] = med[spikes]
    return grid


def _dst_grid_for_bbox(bbox_wgs84, dst_crs: str, max_side: int):
    """Uniform square-cell target grid (transform, w, h, cell) for a WGS84
    bbox reprojected into dst_crs. Shrinks 1.5% per side: the reprojected
    source footprint is a rotated quad and the envelope corners fall outside
    it (any remaining sliver is dilated over in _fill_nan_by_dilation)."""
    west, south, east, north = transform_bounds("EPSG:4326", dst_crs, *bbox_wgs84)
    margin_x = (east - west) * 0.015
    margin_y = (north - south) * 0.015
    west, east = west + margin_x, east - margin_x
    south, north = south + margin_y, north - margin_y
    cell = max(east - west, north - south) / (max_side - 1)
    width = max(2, int(round((east - west) / cell)) + 1)
    height = max(2, int(round((north - south) / cell)) + 1)
    return rasterio.Affine(cell, 0.0, west, 0.0, -cell, north), width, height, cell


def _reproject_to_grid(band, src_transform, src_crs, src_nodata, dst_crs, dst_transform, width, height):
    dst = np.full((height, width), np.nan, dtype=np.float64)
    reproject(
        source=band,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        src_nodata=src_nodata,
        dst_nodata=np.nan,
        # Cubic so coarse posts become a smooth continuous surface rather
        # than visible stair-steps on the 3D mesh.
        resampling=Resampling.cubic,
    )
    return dst


def _read_glo30(file_path: str):
    """(band, transform, crs, nodata, bbox_wgs84) from an AOI's clipped GLO-30."""
    with rasterio.open(file_path) as src:
        band = src.read(1)
        nodata = src.nodata
        # Copernicus DEM clips carry untagged zero-fill along mosaic edges
        # (nodata=None). If the real terrain sits well above sea level, exact
        # zeros are certainly fill — mask them so they don't render as chasms.
        if nodata is None and (band == 0).any():
            nonzero = band[band != 0]
            if nonzero.size and nonzero.min() > 50:
                nodata = 0
        bbox_wgs84 = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        return band, src.transform, src.crs, nodata, bbox_wgs84


def _warp_tiles_into_grid(paths: list[str], dst_crs, dst_transform, width, height,
                          default_nodata: float | None) -> np.ndarray:
    """Warps each tile straight into the target grid (GDAL's warper is
    nodata-aware, so voids become NaN instead of contaminating the cubic
    kernel the way a nearest-decimated merge did), later tiles filling only
    what earlier ones left as NaN."""
    dst = np.full((height, width), np.nan, dtype=np.float64)
    for p in paths:
        with rasterio.open(p) as src:
            nodata = src.nodata if src.nodata is not None else default_nodata
            tmp = np.full((height, width), np.nan, dtype=np.float64)
            reproject(
                source=rasterio.band(src, 1),
                destination=tmp,
                src_nodata=nodata,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                dst_nodata=np.nan,
                resampling=Resampling.cubic,
            )
        hole = np.isnan(dst)
        dst[hole] = tmp[hole]
    dst[dst <= -1000] = np.nan   # belt-and-braces for unset nodata
    return dst


_glo_raw_bounds_cache: dict[str, tuple] = {}


def _glo30_raw_covering(bbox: tuple[float, float, float, float]) -> list[str]:
    """Raw 1-degree Copernicus tiles from the shared ingestion cache that
    intersect `bbox` — used as the blunder-free radar reference for HMA."""
    cache_dir = Path(get_settings().data_dir) / "_dem_tile_cache" / "raw"
    paths = []
    if not cache_dir.is_dir():
        return paths
    w, s, e, n = bbox
    for p in sorted(cache_dir.glob("*.tif")):
        key = str(p)
        if key not in _glo_raw_bounds_cache:
            try:
                with rasterio.open(p) as src:
                    _glo_raw_bounds_cache[key] = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
            except rasterio.errors.RasterioIOError:
                continue
        tw, ts, te, tn = _glo_raw_bounds_cache[key]
        if tw < e and te > w and ts < n and tn > s:
            paths.append(key)
    return paths


def _fuse_with_glo30(grid: np.ndarray, bbox_wgs84, dst_crs, dst_transform, width, height) -> np.ndarray:
    """Cross-validates the HMA stereo grid against GLO-30 radar. Stereo
    blunders (cloud/snow correlation errors — the corridor build had a whole
    false 4,500 m plateau) and water-surface voids are replaced by GLO-30,
    shifted by the scenes' median offset so the two vertical datums
    (ellipsoid vs geoid, ~45 m apart here) join seamlessly."""
    ref_paths = _glo30_raw_covering(bbox_wgs84)
    if not ref_paths:
        return grid
    ref = _warp_tiles_into_grid(ref_paths, dst_crs, dst_transform, width, height, default_nodata=None)
    both = np.isfinite(grid) & np.isfinite(ref)
    if not both.any():
        return grid
    offset = float(np.median(grid[both] - ref[both]))
    bad = np.isfinite(ref) & (~np.isfinite(grid) | (np.abs(grid - ref - offset) > 150.0))
    grid[bad] = ref[bad] + offset
    return grid


def _fill_from_registered_clip(grid: np.ndarray, clip_path: str, dst_crs, dst_transform,
                               width, height) -> np.ndarray:
    """Fills voids in the shared-mosaic grid from the AOI's own registered DEM.

    `_hma_covering` decides coverage from tile *bounding boxes* on a 5x5
    lattice, which says nothing about whether those pixels carry data. Over the
    Thakot end of the corridor the shared HMA mosaic is a stereo void: tile-367
    claims the footprint but warps to 0% valid on seg_019/020 and 1.2% on
    seg_021, while each AOI's own registered clip is ~71% valid over the same
    ground. Before this, seg_019/020 raised 422 and — worse — seg_021 through
    seg_029 passed the `isfinite().any()` check on a handful of real cells and
    had the rest invented by void dilation, so the viewer and the flow solver
    ran on fabricated terrain that looked plausible.

    Real measured elevations beat interpolated ones, so holes are filled from
    the clip, median-shifted onto the mosaic's datum where the two overlap."""
    holes = ~np.isfinite(grid)
    if not holes.any():
        return grid
    try:
        band, src_transform, src_crs, nodata, _ = _read_glo30(clip_path)
    except rasterio.errors.RasterioIOError:
        return grid
    clip = _reproject_to_grid(band, src_transform, src_crs, nodata,
                              dst_crs, dst_transform, width, height)
    both = np.isfinite(grid) & np.isfinite(clip)
    # Median offset reconciles vertical datums when the clip is GLO-30 rather
    # than HMA; with no overlap there is nothing to reconcile and the clip
    # simply becomes the surface.
    offset = float(np.median(grid[both] - clip[both])) if both.any() else 0.0
    fillable = holes & np.isfinite(clip)
    grid[fillable] = clip[fillable] + offset
    return grid


def _build_grid(cache_tag: str, bbox_wgs84, dst_crs: str, max_side: int, glo30_path: str | None):
    """Returns (heights float32 row0=north, dst_transform, cell_m, source_name).
    Prefers the HMA 8 m mosaic when it fully covers the footprint; otherwise
    falls back to the AOI's GLO-30 clip."""
    hma_paths = _hma_covering(bbox_wgs84)
    key = (cache_tag, max_side, dst_crs, tuple(hma_paths) if hma_paths else glo30_path)
    if key in _GRID_CACHE:
        return _GRID_CACHE[key]

    dst_transform, width, height, cell = _dst_grid_for_bbox(bbox_wgs84, dst_crs, max_side)
    if hma_paths:
        grid = _warp_tiles_into_grid(hma_paths, dst_crs, dst_transform, width, height, default_nodata=-9999.0)
        if glo30_path:
            grid = _fill_from_registered_clip(grid, glo30_path, dst_crs, dst_transform, width, height)
        grid = _fuse_with_glo30(grid, bbox_wgs84, dst_crs, dst_transform, width, height)
        source = "hma_8m"
    elif glo30_path:
        band, src_transform, src_crs, nodata, _ = _read_glo30(glo30_path)
        grid = _reproject_to_grid(band, src_transform, src_crs, nodata, dst_crs, dst_transform, width, height)
        source = "copernicus_glo30"
    else:
        raise HTTPException(status_code=404, detail="no DEM source covers this footprint")

    if not np.isfinite(grid).any():
        raise HTTPException(status_code=422, detail="DEM has no valid data in target grid")
    grid = _fill_voids(grid)
    if source == "hma_8m":
        grid = _despike(grid, cell)
    heights = grid.astype(np.float32)

    result = (heights, dst_transform, cell, source)
    if len(_GRID_CACHE) >= _GRID_CACHE_MAX:
        _GRID_CACHE.pop(next(iter(_GRID_CACHE)))
    _GRID_CACHE[key] = result
    return result


def _clamp_size(size: int) -> int:
    return max(64, min(_MAX_GRID, size))


def _meta_payload(heights, transform, cell, dst_crs):
    h, w = heights.shape
    west, north = transform.c, transform.f
    east = west + cell * (w - 1)
    south = north - cell * (h - 1)
    # Corner lon/lats of the projected rectangle. The viewer bilinearly
    # interpolates these across the grid to place satellite imagery — over
    # these extents that approximation is sub-metre to metre level.
    lons, lats = warp_transform(dst_crs, "EPSG:4326", [west, east, west, east], [north, north, south, south])
    return {
        "crs": dst_crs,
        "grid": {"width": w, "height": h, "cell_size_m": cell},
        "elevation": {"min": float(np.min(heights)), "max": float(np.max(heights))},
        "corners_wgs84": {
            "nw": [lons[0], lats[0]], "ne": [lons[1], lats[1]],
            "sw": [lons[2], lats[2]], "se": [lons[3], lats[3]],
        },
        "proj_rect": {"west": west, "south": south, "east": east, "north": north},
    }


# ---------------------------------------------------------------------------
# Pre-baked satellite drape
#
# data/_imagery_cache/{tag}.jpg is Esri World Imagery already fetched at native
# zoom and warped into this AOI's projected terrain rectangle, so the viewer
# drops it straight onto the mesh instead of stitching tiles and running a
# per-pixel mercator warp on the browser's main thread every load. Baked
# host-side by backend/scripts/bake_terrain_imagery.py (containers have no
# outbound network). Absent bake -> meta reports imagery: null and the viewer
# falls back to its in-browser tile path.
# ---------------------------------------------------------------------------
_IMAGERY_SIDECAR_CACHE: dict[str, tuple[float, dict]] = {}


def _imagery_dir() -> Path:
    return Path(get_settings().data_dir) / "_imagery_cache"


def _imagery_paths(tag: str) -> tuple[Path, Path]:
    d = _imagery_dir()
    return d / f"{tag}.jpg", d / f"{tag}.json"


def _imagery_payload(tag: str, url: str) -> dict | None:
    """Registration sidecar for a baked drape, or None if it isn't baked."""
    jpg, sidecar = _imagery_paths(tag)
    if not jpg.is_file() or not sidecar.is_file():
        return None
    key = str(sidecar)
    mtime = sidecar.stat().st_mtime
    cached = _IMAGERY_SIDECAR_CACHE.get(key)
    if cached is None or cached[0] != mtime:
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        _IMAGERY_SIDECAR_CACHE[key] = (mtime, data)
    data = _IMAGERY_SIDECAR_CACHE[key][1]
    return {
        "url": url,
        "source": data.get("source"),
        "zoom": data.get("zoom"),
        "crs": data.get("crs"),
        # uv 0..1 of the drape spans exactly this projected rectangle. It is
        # the rectangle of the grid the bake ran against, which need not be the
        # one this request built (different `size`), so the viewer offsets the
        # texture rather than assuming a 1:1 match.
        "proj_rect": data.get("proj_rect"),
        "width": data.get("width"),
        "height": data.get("height"),
        "resolution_m": data.get("resolution_m"),
        "baked_at": data.get("baked_at"),
    }


def _pyramid_manifest(tag: str) -> dict | None:
    path = _imagery_dir() / f"{tag}.pyramid.json"
    if not path.is_file():
        return None
    key = str(path)
    mtime = path.stat().st_mtime
    cached = _IMAGERY_SIDECAR_CACHE.get(key)
    if cached is None or cached[0] != mtime:
        try:
            _IMAGERY_SIDECAR_CACHE[key] = (mtime, json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            return None
    return _IMAGERY_SIDECAR_CACHE[key][1]


def _pyramid_payload(tag: str, base_url: str) -> dict | None:
    """Summary of the LOD quadtree drape for /terrain/meta, or None if only a
    flat bake exists.

    Deliberately *without* the node index: that lists every baked node (~10k
    for the corridor) and belongs behind its own cacheable URL rather than in
    the payload the viewer blocks on at startup."""
    data = _pyramid_manifest(tag)
    if data is None:
        return None
    return {
        "manifest_url": f"{base_url}/pyramid.json",
        "node_url_template": f"{base_url}/node/{{level}}/{{x}}/{{y}}.jpg",
        "source": data.get("source"),
        "crs": data.get("crs"),
        "proj_rect": data.get("proj_rect"),
        "root_size_m": data.get("root_size_m"),
        "node_px": data.get("node_px"),
        "levels": data.get("levels"),
        "node_count": len(data.get("nodes", [])),
        # False while a bake is still deepening the tree. The drape is usable
        # either way — it just doesn't reach its finest level yet.
        "complete": data.get("complete", True),
        "baked_at": data.get("baked_at"),
    }


def _pyramid_manifest_response(tag: str, base_url: str) -> dict:
    data = _pyramid_manifest(tag)
    if data is None:
        raise HTTPException(
            status_code=404,
            detail=f"no imagery pyramid for '{tag}' — "
                   "run backend/scripts/bake_terrain_imagery.py --pyramid",
        )
    out = dict(data)
    out["node_url_template"] = f"{base_url}/node/{{level}}/{{x}}/{{y}}.jpg"
    return out


def _pyramid_node_response(tag: str, level: int, x: int, y: int) -> FileResponse:
    # Path components are ints from the route signature, so they cannot escape
    # the cache directory.
    node = _imagery_dir() / tag / str(level) / f"{x}_{y}.jpg"
    if not node.is_file():
        raise HTTPException(status_code=404, detail=f"no pyramid node {level}/{x}/{y}")
    return FileResponse(
        node, media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=604800"},
    )


def _imagery_response(tag: str) -> FileResponse:
    jpg, _ = _imagery_paths(tag)
    if not jpg.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"no baked imagery for '{tag}' — run backend/scripts/bake_terrain_imagery.py",
        )
    return FileResponse(
        jpg,
        media_type="image/jpeg",
        # Immutable in practice: a re-bake is a deliberate offline step, and
        # the viewer only fetches this after meta told it the drape exists.
        headers={"Cache-Control": "public, max-age=86400"},
    )


def _heights_response(heights: np.ndarray) -> Response:
    return Response(
        content=np.ascontiguousarray(heights, dtype="<f4").tobytes(),
        media_type="application/octet-stream",
        headers={"Cache-Control": "max-age=3600"},
    )


# ---------------------------------------------------------------------------
# AOI terrain (lakes and individual corridor segments)
# ---------------------------------------------------------------------------
async def _aoi_grid_inputs(db, code: str):
    aoi = (await db.execute(select(AOI).where(AOI.code == code))).scalar_one_or_none()
    if aoi is None:
        raise HTTPException(status_code=404, detail=f"AOI '{code}' not found")
    tile = (
        await db.execute(
            select(DEMTile)
            .where(DEMTile.aoi_id == aoi.id)
            .order_by(DEMTile.downloaded_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if tile is None:
        raise HTTPException(status_code=404, detail=f"no DEM tile yet for AOI '{code}'")
    dst_crs = (aoi.config_snapshot or {}).get("crs_projected")
    if not dst_crs:
        raise HTTPException(status_code=422, detail=f"AOI '{code}' has no crs_projected configured")
    # The registered GLO-30 clip defines the footprint (AOI + its buffer);
    # HMA, when available, is sampled over that same footprint so switching
    # sources never changes the terrain extent.
    with rasterio.open(tile.file_path) as src:
        bbox_wgs84 = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    return aoi, tile, bbox_wgs84, dst_crs


@router.get("/aois/{code}/terrain/meta")
async def aoi_terrain_meta(code: str, db: DbSession, size: int = Query(_DEFAULT_GRID)) -> dict:
    size = _clamp_size(size)
    aoi, tile, bbox_wgs84, dst_crs = await _aoi_grid_inputs(db, code)
    heights, transform, cell, source = _build_grid(f"aoi:{code}", bbox_wgs84, dst_crs, size, tile.file_path)
    payload = _meta_payload(heights, transform, cell, dst_crs)

    lake_seed = None
    seed = (aoi.config_snapshot or {}).get("lake_seed_point")
    if seed:
        rect = payload["proj_rect"]
        sx, sy = warp_transform("EPSG:4326", dst_crs, [seed["lon"]], [seed["lat"]])
        u = (sx[0] - rect["west"]) / (rect["east"] - rect["west"])
        v = (rect["north"] - sy[0]) / (rect["north"] - rect["south"])
        if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            lake_seed = {"lon": seed["lon"], "lat": seed["lat"], "u": u, "v": v}

    payload.update(
        aoi=aoi.code,
        name=aoi.name,
        dem_source=source,
        lake_seed=lake_seed,
        heights_url=f"/aois/{code}/terrain/heights.bin?size={size}",
        imagery=_imagery_payload(f"aoi_{code}", f"/aois/{code}/terrain/imagery"),
        imagery_pyramid=_pyramid_payload(f"aoi_{code}", f"/aois/{code}/terrain/imagery"),
    )
    return payload


@router.get("/aois/{code}/terrain/heights.bin")
async def aoi_terrain_heights(code: str, db: DbSession, size: int = Query(_DEFAULT_GRID)) -> Response:
    size = _clamp_size(size)
    _aoi, tile, bbox_wgs84, dst_crs = await _aoi_grid_inputs(db, code)
    heights, _t, _c, _s = _build_grid(f"aoi:{code}", bbox_wgs84, dst_crs, size, tile.file_path)
    return _heights_response(heights)


@router.get("/aois/{code}/terrain/imagery")
async def aoi_terrain_imagery(code: str) -> FileResponse:
    return _imagery_response(f"aoi_{code}")


@router.get("/aois/{code}/terrain/imagery/pyramid.json")
async def aoi_terrain_pyramid(code: str) -> dict:
    return _pyramid_manifest_response(f"aoi_{code}", f"/aois/{code}/terrain/imagery")


@router.get("/aois/{code}/terrain/imagery/node/{level}/{x}/{y}.jpg")
async def aoi_terrain_imagery_node(code: str, level: int, x: int, y: int) -> FileResponse:
    return _pyramid_node_response(f"aoi_{code}", level, x, y)


# ---------------------------------------------------------------------------
# Corridor terrain (one grid over the union of all segment footprints)
# ---------------------------------------------------------------------------
async def _corridor_grid_inputs(db, code: str):
    corridor = (await db.execute(select(Corridor).where(Corridor.code == code))).scalar_one_or_none()
    if corridor is None:
        raise HTTPException(status_code=404, detail=f"corridor '{code}' not found")
    boundaries = (
        await db.execute(
            select(AOI.boundary)
            .join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
            .where(CorridorSegment.corridor_id == corridor.id)
        )
    ).scalars().all()
    if not boundaries:
        raise HTTPException(status_code=404, detail=f"corridor '{code}' has no segments")
    w = s = float("inf")
    e = n = float("-inf")
    for b in boundaries:
        bw, bs, be, bn = to_shape(b).bounds
        w, s, e, n = min(w, bw), min(s, bs), max(e, be), max(n, bn)
    # Segment boundaries are already road-buffered; pad a little so valley
    # walls at the footprint edge aren't clipped mid-slope.
    pad = 0.01
    bbox_wgs84 = (w - pad, s - pad, e + pad, n + pad)
    dst_crs = (corridor.config_snapshot or {}).get("crs_projected", "EPSG:32643")
    return corridor, len(boundaries), bbox_wgs84, dst_crs


@router.get("/corridors/{code}/terrain/meta")
async def corridor_terrain_meta(code: str, db: DbSession, size: int = Query(_MAX_GRID)) -> dict:
    size = _clamp_size(size)
    corridor, n_segments, bbox_wgs84, dst_crs = await _corridor_grid_inputs(db, code)
    heights, transform, cell, source = _build_grid(f"corridor:{code}", bbox_wgs84, dst_crs, size, None)
    payload = _meta_payload(heights, transform, cell, dst_crs)
    payload.update(
        aoi=corridor.code,
        name=f"{corridor.name} — full corridor ({n_segments} segments)",
        dem_source=source,
        lake_seed=None,
        heights_url=f"/corridors/{code}/terrain/heights.bin?size={size}",
        imagery=_imagery_payload(f"corridor_{code}", f"/corridors/{code}/terrain/imagery"),
        imagery_pyramid=_pyramid_payload(f"corridor_{code}", f"/corridors/{code}/terrain/imagery"),
    )
    return payload


@router.get("/corridors/{code}/terrain/heights.bin")
async def corridor_terrain_heights(code: str, db: DbSession, size: int = Query(_MAX_GRID)) -> Response:
    size = _clamp_size(size)
    _corridor, _n, bbox_wgs84, dst_crs = await _corridor_grid_inputs(db, code)
    heights, _t, _c, _s = _build_grid(f"corridor:{code}", bbox_wgs84, dst_crs, size, None)
    return _heights_response(heights)


@router.get("/corridors/{code}/terrain/imagery")
async def corridor_terrain_imagery(code: str) -> FileResponse:
    return _imagery_response(f"corridor_{code}")


@router.get("/corridors/{code}/terrain/imagery/pyramid.json")
async def corridor_terrain_pyramid(code: str) -> dict:
    return _pyramid_manifest_response(f"corridor_{code}", f"/corridors/{code}/terrain/imagery")


@router.get("/corridors/{code}/terrain/imagery/node/{level}/{x}/{y}.jpg")
async def corridor_terrain_imagery_node(code: str, level: int, x: int, y: int) -> FileResponse:
    return _pyramid_node_response(f"corridor_{code}", level, x, y)


# ---------------------------------------------------------------------------
# Buildings (GlobalBuildingAtlas LoD1 extracts, footprint polygons + heights)
#
# data/_buildings_cache/*.geojson are pre-extracted from the TUM
# GlobalBuildingAtlas LoD1 GeoParquet on source.coop (the backend container
# has no outbound network, so extraction runs host-side; see the extraction
# note in docs). Served filtered to the requesting AOI/corridor footprint so
# corridor segments automatically reuse the corridor-wide extract.
# ---------------------------------------------------------------------------
_BUILDINGS_FILE_CACHE: dict[str, tuple[float, list]] = {}


def _geom_bbox(geom: dict) -> tuple[float, float, float, float]:
    w = s = float("inf")
    e = n = float("-inf")

    def walk(c):
        nonlocal w, s, e, n
        if isinstance(c[0], (int, float)):
            w, s = min(w, c[0]), min(s, c[1])
            e, n = max(e, c[0]), max(n, c[1])
        else:
            for cc in c:
                walk(cc)

    walk(geom["coordinates"])
    return w, s, e, n


def _all_building_features() -> list:
    cache_dir = Path(get_settings().data_dir) / "_buildings_cache"
    out = []
    if not cache_dir.is_dir():
        return out
    for p in sorted(cache_dir.glob("*.geojson")):
        key = str(p)
        mtime = p.stat().st_mtime
        cached = _BUILDINGS_FILE_CACHE.get(key)
        if cached is None or cached[0] != mtime:
            try:
                fc = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            items = [(_geom_bbox(f["geometry"]), f) for f in fc.get("features", []) if f.get("geometry")]
            _BUILDINGS_FILE_CACHE[key] = (mtime, items)
        out.extend(_BUILDINGS_FILE_CACHE[key][1])
    return out


def _buildings_in_bbox(bbox: tuple[float, float, float, float], limit: int) -> dict:
    w, s, e, n = bbox
    feats = []
    total = 0
    for (bw, bs, be, bn), f in _all_building_features():
        if bw < e and be > w and bs < n and bn > s:
            total += 1
            if len(feats) < limit:
                feats.append(f)
    return {"type": "FeatureCollection", "features": feats, "count": total, "truncated": total > len(feats)}


# ---------------------------------------------------------------------------
# Risk hotspots: peak cells of the susceptibility rasters, so the 3D viewer
# can release landslides exactly where the risk model says the slope is most
# likely to fail — the model picks *where*, the physics simulates *what*.
# ---------------------------------------------------------------------------
_HOTSPOT_CACHE: dict[str, tuple[float, list]] = {}


def _raster_hotspots(file_path: str) -> list[tuple[float, float, float]]:
    """Top local maxima of one susceptibility raster as (score, lon, lat).
    Block-max coarsening (~64 m) plus greedy separation keeps them distinct
    slope units instead of five pixels of the same hot patch."""
    mtime = Path(file_path).stat().st_mtime
    cached = _HOTSPOT_CACHE.get(file_path)
    if cached is not None and cached[0] == mtime:
        return cached[1]

    with rasterio.open(file_path) as src:
        band = src.read(1).astype(np.float64)
        if src.nodata is not None and not np.isnan(src.nodata):
            band[band == src.nodata] = np.nan
        block = max(1, int(round(64.0 / max(src.res[0], 1e-6))))
        h, w = band.shape
        ph, pw = (-h) % block, (-w) % block
        padded = np.pad(band, ((0, ph), (0, pw)), constant_values=np.nan)
        blocks = padded.reshape(padded.shape[0] // block, block, padded.shape[1] // block, block)
        with np.errstate(all="ignore"):
            coarse = np.nanmax(np.nanmax(blocks, axis=3), axis=1)

        # NaN sorts *last* ascending, i.e. first once reversed — rank on a
        # -inf-filled copy so empty blocks can't shadow the real maxima.
        rankable = np.where(np.isfinite(coarse), coarse, -np.inf)
        order = np.argsort(rankable, axis=None)[::-1]
        sep = max(1, int(round(400.0 / (src.res[0] * block))))
        picked: list[tuple[int, int]] = []
        out = []
        for flat in order[:400]:
            r, c = divmod(int(flat), coarse.shape[1])
            score = rankable[r, c]
            if not np.isfinite(score):
                break
            if any(abs(r - pr) < sep and abs(c - pc) < sep for pr, pc in picked):
                continue
            picked.append((r, c))
            x, y = src.transform * ((c + 0.5) * block, (r + 0.5) * block)
            lons, lats = warp_transform(src.crs, "EPSG:4326", [x], [y])
            out.append((float(score), lons[0], lats[0]))
            if len(out) >= 6:
                break

    _HOTSPOT_CACHE[file_path] = (mtime, out)
    return out


async def _risk_hotspots(db, aoi_ids: list, bbox: tuple, count: int) -> dict:
    rows = (
        await db.execute(
            select(RasterProduct)
            .where(RasterProduct.aoi_id.in_(aoi_ids), RasterProduct.product_type == "susceptibility")
            .order_by(RasterProduct.produced_at.desc())
        )
    ).scalars().all()
    latest = {}
    for r in rows:
        latest.setdefault(str(r.aoi_id), r)

    candidates: list[tuple[float, float, float]] = []
    for r in latest.values():
        try:
            candidates.extend(_raster_hotspots(r.file_path))
        except (OSError, rasterio.errors.RasterioIOError):
            continue

    w, s, e, n = bbox
    candidates = [c for c in candidates if w <= c[1] <= e and s <= c[2] <= n]
    candidates.sort(reverse=True)
    sep_deg = 0.004   # ~400 m: adjacent segments overlap, dedupe across them
    chosen: list[tuple[float, float, float]] = []
    for sc, lon, lat in candidates:
        if any(abs(lon - o[1]) < sep_deg and abs(lat - o[2]) < sep_deg for o in chosen):
            continue
        chosen.append((sc, lon, lat))
        if len(chosen) >= count:
            break
    return {
        "hotspots": [{"score": round(sc, 1), "lon": lon, "lat": lat} for sc, lon, lat in chosen],
        "max_score": round(candidates[0][0], 1) if candidates else None,
        "rasters": len(latest),
    }


@router.get("/aois/{code}/terrain/risk-hotspots")
async def aoi_risk_hotspots(code: str, db: DbSession, count: int = Query(5)) -> dict:
    aoi, _tile, bbox_wgs84, _crs = await _aoi_grid_inputs(db, code)
    return await _risk_hotspots(db, [aoi.id], bbox_wgs84, max(1, min(count, 20)))


@router.get("/corridors/{code}/terrain/risk-hotspots")
async def corridor_risk_hotspots(code: str, db: DbSession, count: int = Query(5)) -> dict:
    corridor, _n, bbox_wgs84, _crs = await _corridor_grid_inputs(db, code)
    aoi_ids = (
        await db.execute(select(CorridorSegment.aoi_id).where(CorridorSegment.corridor_id == corridor.id))
    ).scalars().all()
    return await _risk_hotspots(db, list(aoi_ids), bbox_wgs84, max(1, min(count, 20)))


@router.get("/aois/{code}/terrain/buildings")
async def aoi_terrain_buildings(code: str, db: DbSession, limit: int = Query(60000)) -> dict:
    _aoi, _tile, bbox_wgs84, _crs = await _aoi_grid_inputs(db, code)
    return _buildings_in_bbox(bbox_wgs84, max(1, min(limit, 100000)))


@router.get("/corridors/{code}/terrain/buildings")
async def corridor_terrain_buildings(code: str, db: DbSession, limit: int = Query(60000)) -> dict:
    _corridor, _n, bbox_wgs84, _crs = await _corridor_grid_inputs(db, code)
    return _buildings_in_bbox(bbox_wgs84, max(1, min(limit, 100000)))
