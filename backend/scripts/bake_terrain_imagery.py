"""Pre-bakes the 3D simulator's satellite drape, host-side.

Why this exists
---------------
`viewer/terrain3d.js` used to stitch Esri World Imagery XYZ tiles in the
browser and warp them per-pixel from web-mercator into the projected DEM grid
on the main thread, every single page load. That capped quality twice over: the
zoom was clamped to z16 (~1.95 m/px at this latitude) to keep the tile count and
the JS warp loop survivable, and nothing was ever cached beyond the browser's
HTTP cache, so the multi-second warp re-ran on every reload.

Esri's native ceiling over the KKH corridor is z18 (~0.49 m/px — z19 returns the
"Map data not yet available" placeholder), so the browser path was throwing away
4x linear detail. This script does the fetch + warp once, ahead of time, at
native zoom, and writes a ready-to-drape JPEG registered to exactly the same
projected rectangle the heightmap uses. The viewer then does zero stitching and
zero warping: one image load, straight into the terrain material.

It runs on the *host* because the backend/worker containers have no outbound
network (see docker-compose.yml). It needs no database — footprint and
projection come from the running backend's own `/terrain/meta`, which
guarantees the drape is registered against the identical grid the mesh is
built from rather than a re-derived approximation of it.

Two caches, both under `data/`:
  _imagery_tile_cache/{z}/{x}/{y}.jpg   raw tiles, shared across every bake
  _imagery_cache/{tag}.jpg + .json      the warped drape + its registration

Tiles are only ever fetched once, so re-baking at a different output size or
after a DEM change costs no network. Note Esri's World Imagery terms permit
caching for your own use but not redistribution — keep `data/` out of anything
you publish.

Usage (from the repo root, with the stack up):
  python backend/scripts/bake_terrain_imagery.py --code corridor:thakot_dasu_kkh
  python backend/scripts/bake_terrain_imagery.py --code kkh_seg_042
  python backend/scripts/bake_terrain_imagery.py --all-segments      # slow
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform as warp_transform

Image.MAX_IMAGE_PIXELS = None
# GDAL sizes its block cache from total RAM by default; on a memory-tight
# host that competes directly with the warp output buffer.
os.environ.setdefault("GDAL_CACHEMAX", "128")

TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery"
    "/MapServer/tile/{z}/{y}/{x}"
)
SOURCE_NAME = "esri_world_imagery"
USER_AGENT = "landslide-ews/1.0 (terrain drape bake; contact: repo owner)"

# Esri serves real imagery to z18 over the Karakoram Highway corridor and a
# grey "Map data not yet available" placeholder above that. The probe below
# still verifies per-footprint rather than trusting this constant.
DEFAULT_MAX_ZOOM = 18
MIN_ZOOM = 8
TILE_PX = 256
EARTH_CIRC = 2 * math.pi * 6378137.0


# ---------------------------------------------------------------------------
# Web-mercator tile helpers
# ---------------------------------------------------------------------------
def lonlat_to_tile_xy(lon: float, lat: float, z: float) -> tuple[float, float]:
    s = math.sin(math.radians(lat))
    x = (lon + 180.0) / 360.0 * 2**z
    y = (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * 2**z
    return x, y


def zoom_resolution_m(z: int, lat: float) -> float:
    """Ground sample distance of one tile pixel at zoom `z` and latitude."""
    return EARTH_CIRC * math.cos(math.radians(lat)) / (TILE_PX * 2**z)


def tile_mercator_transform(z: int, tx0: int, ty0: int) -> Affine:
    """Affine of a tile mosaic whose top-left tile is (tx0, ty0), in EPSG:3857."""
    px = EARTH_CIRC / (TILE_PX * 2**z)
    origin_x = -EARTH_CIRC / 2 + tx0 * TILE_PX * px
    origin_y = EARTH_CIRC / 2 - ty0 * TILE_PX * px
    return Affine(px, 0.0, origin_x, 0.0, -px, origin_y)


# ---------------------------------------------------------------------------
# Tile fetching + cache
# ---------------------------------------------------------------------------
def tile_cache_path(data_dir: Path, z: int, x: int, y: int) -> Path:
    return data_dir / "_imagery_tile_cache" / str(z) / str(x) / f"{y}.jpg"


def fetch_tile(data_dir: Path, z: int, x: int, y: int, retries: int = 3) -> Path | None:
    """Returns the cached tile path, downloading it if absent. None on failure."""
    path = tile_cache_path(data_dir, z, x, y)
    if path.is_file() and path.stat().st_size > 0:
        return path
    url = TILE_URL.format(z=z, x=x, y=y)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = resp.read()
            if not body:
                return None
            path.parent.mkdir(parents=True, exist_ok=True)
            # Write via a temp name so an interrupted run can't leave a
            # truncated tile that later looks like a valid cache hit.
            tmp = path.with_suffix(".part")
            tmp.write_bytes(body)
            tmp.replace(path)
            return path
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
            if attempt == retries - 1:
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def is_placeholder(path: Path) -> bool:
    """True for Esri's grey 'Map data not yet available' no-coverage tile.

    Real imagery is never neutral grey across the whole frame — even snow and
    river silt carry a channel spread — so a near-zero R/G/B spread over
    essentially every pixel is a reliable no-data signature."""
    try:
        arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    except (OSError, ValueError):
        return True
    spread = arr.max(axis=2) - arr.min(axis=2)
    return float((spread < 4).mean()) > 0.98


def probe_zoom(data_dir: Path, bbox_lonlat, z: int) -> bool:
    """Does zoom `z` have real coverage over this footprint? Samples a 3x3
    lattice; any placeholder means the level isn't usable here."""
    w, s, e, n = bbox_lonlat
    for iy in range(3):
        lat = s + (n - s) * iy / 2
        for ix in range(3):
            lon = w + (e - w) * ix / 2
            tx, ty = lonlat_to_tile_xy(lon, lat, z)
            path = fetch_tile(data_dir, z, int(tx), int(ty))
            if path is None or is_placeholder(path):
                return False
    return True


def download_tiles(data_dir: Path, z: int, tx0: int, tx1: int, ty0: int, ty1: int,
                   workers: int) -> tuple[int, int]:
    jobs = [(x, y) for y in range(ty0, ty1 + 1) for x in range(tx0, tx1 + 1)]
    total = len(jobs)
    done = ok = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_tile, data_dir, z, x, y) for x, y in jobs]
        for fut in futures:
            done += 1
            if fut.result() is not None:
                ok += 1
            if done % 100 == 0 or done == total:
                print(f"  tiles {done}/{total} ({ok} ok)", end="\r", flush=True)
    print()
    return ok, total


# ---------------------------------------------------------------------------
# Mosaic + warp
# ---------------------------------------------------------------------------
def build_mosaic(data_dir: Path, z: int, tx0: int, tx1: int, ty0: int, ty1: int,
                 out_path: Path) -> None:
    """Writes the tile block as one EPSG:3857 GeoTIFF, tile by tile, so peak
    memory stays at one 256x256 tile rather than the whole mosaic."""
    width = (tx1 - tx0 + 1) * TILE_PX
    height = (ty1 - ty0 + 1) * TILE_PX
    profile = {
        "driver": "GTiff", "dtype": "uint8", "count": 3,
        "width": width, "height": height,
        "crs": "EPSG:3857", "transform": tile_mercator_transform(z, tx0, ty0),
        "tiled": True, "blockxsize": 256, "blockysize": 256,
        "compress": "deflate", "nodata": 0,
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                path = tile_cache_path(data_dir, z, tx, ty)
                if not path.is_file():
                    continue
                try:
                    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
                except (OSError, ValueError):
                    continue
                if arr.shape[:2] != (TILE_PX, TILE_PX):
                    continue
                window = rasterio.windows.Window(
                    (tx - tx0) * TILE_PX, (ty - ty0) * TILE_PX, TILE_PX, TILE_PX
                )
                dst.write(np.transpose(arr, (2, 0, 1)), window=window)


def discard_temp(path: Path) -> None:
    """Best-effort delete of a scratch raster.

    On Windows GDAL can still hold a handle briefly after the rasterio dataset
    is closed, and the unlink raises Permission denied. That is pure cleanup —
    letting it propagate aborts an otherwise finished segment, which is how
    seg_058 was lost. Retry, then leave the file for the next run's sweep."""
    for _ in range(3):
        try:
            path.unlink(missing_ok=True)
            return
        except (OSError, PermissionError):
            gc.collect()
            time.sleep(0.5)


def warp_to_grid(mosaic_path: Path, dst_crs: str, dst_transform: Affine,
                 out_w: int, out_h: int) -> np.ndarray:
    """Reprojects the mercator mosaic into the DEM's projected grid.

    Lanczos rather than bilinear: at native zoom the drape is close to 1:1 with
    the source pixels and the sharpening kernel is what keeps road edges and
    building corners crisp after reprojection.

    Built directly in (H, W, 3) C order, one band at a time. The obvious
    version — reproject into (3, H, W) then np.transpose — returns a
    *non-contiguous view*, and Image.fromarray silently copies the whole thing
    to make it contiguous. At 8192x8144 that hidden copy is another 200 MB on
    top of the 200 MB buffer and GDAL's cache, which is enough to get the
    process killed on a memory-tight machine."""
    out = np.empty((out_h, out_w, 3), dtype=np.uint8)
    band_buf = np.zeros((out_h, out_w), dtype=np.uint8)
    with rasterio.open(mosaic_path) as src:
        for band in range(3):
            band_buf.fill(0)
            reproject(
                source=rasterio.band(src, band + 1),
                destination=band_buf,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                src_nodata=None,
                dst_nodata=None,
                resampling=Resampling.lanczos,
                num_threads=2,
            )
            out[:, :, band] = band_buf
    del band_buf
    return out


# ---------------------------------------------------------------------------
# Bake
# ---------------------------------------------------------------------------
def meta_url(api: str, code: str, size: int) -> str:
    if code.startswith("corridor:"):
        return f"{api}/corridors/{code.split(':', 1)[1]}/terrain/meta?size={size}"
    return f"{api}/aois/{code}/terrain/meta?size={size}"


def cache_tag(code: str) -> str:
    if code.startswith("corridor:"):
        return f"corridor_{code.split(':', 1)[1]}"
    return f"aoi_{code}"


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def rect_lonlat_bbox(rect: dict, crs: str) -> tuple[float, float, float, float]:
    """Lon/lat envelope of a projected rectangle, densified along the edges —
    the rectangle is a curved quad in geographic space, so its corners alone
    understate the extent."""
    xs, ys = [], []
    steps = 16
    for i in range(steps + 1):
        f = i / steps
        x = rect["west"] + (rect["east"] - rect["west"]) * f
        y = rect["south"] + (rect["north"] - rect["south"]) * f
        xs.extend([x, x, rect["west"], rect["east"]])
        ys.extend([rect["south"], rect["north"], y, y])
    lons, lats = warp_transform(crs, "EPSG:4326", xs, ys)
    return min(lons), min(lats), max(lons), max(lats)


def bake(code: str, api: str, data_dir: Path, size: int, max_px: int,
         max_zoom: int, workers: int, quality: int, force: bool) -> bool:
    tag = cache_tag(code)
    out_dir = data_dir / "_imagery_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob(".*.mosaic.tif"):
        discard_temp(stale)
    jpg_path = out_dir / f"{tag}.jpg"
    json_path = out_dir / f"{tag}.json"
    if jpg_path.is_file() and json_path.is_file() and not force:
        print(f"[{code}] already baked ({jpg_path.name}) — use --force to redo")
        return True

    print(f"[{code}] reading terrain meta…")
    try:
        meta = fetch_json(meta_url(api, code, size))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as err:
        print(f"[{code}] ERROR: terrain meta unavailable ({err}) — is the stack up?")
        return False

    crs = meta["crs"]
    rect = meta["proj_rect"]
    extent_x = rect["east"] - rect["west"]
    extent_y = rect["north"] - rect["south"]
    if extent_x <= 0 or extent_y <= 0:
        print(f"[{code}] ERROR: degenerate terrain rectangle")
        return False

    # Output raster: `max_px` on the long side, aspect matched to the mesh.
    if extent_x >= extent_y:
        out_w = max_px
        out_h = max(2, round(max_px * extent_y / extent_x))
    else:
        out_h = max_px
        out_w = max(2, round(max_px * extent_x / extent_y))
    res_m = extent_x / (out_w - 1)

    bbox = rect_lonlat_bbox(rect, crs)
    centre_lat = (bbox[1] + bbox[3]) / 2

    # Highest zoom that still adds detail at this output resolution — fetching
    # finer tiles than the drape can hold is pure waste.
    ideal = math.log2(EARTH_CIRC * math.cos(math.radians(centre_lat)) / (TILE_PX * res_m))
    z = max(MIN_ZOOM, min(max_zoom, math.ceil(ideal)))

    print(f"[{code}] grid {out_w}x{out_h} @ {res_m:.2f} m/px in {crs}; probing z{z}…")
    while z > MIN_ZOOM and not probe_zoom(data_dir, bbox, z):
        print(f"[{code}]   z{z} has no coverage here, dropping to z{z - 1}")
        z -= 1
    print(f"[{code}] using z{z} ({zoom_resolution_m(z, centre_lat):.2f} m/px native)")

    tx_a, ty_a = lonlat_to_tile_xy(bbox[0], bbox[3], z)   # NW
    tx_b, ty_b = lonlat_to_tile_xy(bbox[2], bbox[1], z)   # SE
    tx0, tx1 = int(math.floor(tx_a)), int(math.floor(tx_b))
    ty0, ty1 = int(math.floor(ty_a)), int(math.floor(ty_b))
    n_tiles = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
    print(f"[{code}] {n_tiles} tiles ({tx1 - tx0 + 1}x{ty1 - ty0 + 1}) at z{z}")

    ok, total = download_tiles(data_dir, z, tx0, tx1, ty0, ty1, workers)
    if ok == 0:
        print(f"[{code}] ERROR: no tiles fetched — leaving the drape unbaked")
        return False
    if ok < total:
        print(f"[{code}] WARNING: {total - ok} tiles missing; those areas stay black")

    # Half-pixel outset so texel *centres* land on the rectangle's endpoints.
    # The viewer maps uv 0..1 onto [west,east]/[south,north] exactly, and uv=0
    # samples a texel centre, not a texel edge.
    px = extent_x / (out_w - 1)
    py = extent_y / (out_h - 1)
    dst_transform = Affine(px, 0.0, rect["west"] - px / 2, 0.0, -py, rect["north"] + py / 2)

    tmp_mosaic = out_dir / f".{tag}.mosaic.tif"
    print(f"[{code}] assembling mosaic… ({out_w * out_h * 3 / 1e6:.0f} MB output buffer)")
    build_mosaic(data_dir, z, tx0, tx1, ty0, ty1, tmp_mosaic)
    print(f"[{code}] warping into {crs}…")
    rgb = warp_to_grid(tmp_mosaic, crs, dst_transform, out_w, out_h)
    discard_temp(tmp_mosaic)

    # Write atomically: a kill mid-encode would otherwise leave a truncated
    # JPEG that the resume check counts as a finished segment.
    tmp_jpg = jpg_path.with_suffix(".part")
    Image.fromarray(rgb, mode="RGB").save(
        tmp_jpg, format="JPEG", quality=quality, optimize=True, progressive=True
    )
    del rgb
    gc.collect()
    tmp_jpg.replace(jpg_path)
    json_path.write_text(json.dumps({
        "tag": tag,
        "code": code,
        "source": SOURCE_NAME,
        "zoom": z,
        "crs": crs,
        # Node rectangle: uv 0..1 across the drape maps exactly onto these
        # projected coordinates, which is how the viewer registers it against
        # the mesh even if the heightmap was built at a different `size`.
        "proj_rect": rect,
        "width": out_w,
        "height": out_h,
        "resolution_m": res_m,
        "native_resolution_m": zoom_resolution_m(z, centre_lat),
        "tiles": {"count": n_tiles, "fetched": ok, "missing": total - ok},
        "meta_size": size,
        "baked_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")

    mb = jpg_path.stat().st_size / 1e6
    print(f"[{code}] baked {jpg_path.name} — {out_w}x{out_h}, {res_m:.2f} m/px, {mb:.1f} MB\n")
    return True


# ---------------------------------------------------------------------------
# Quadtree pyramid
#
# One flat drape can't serve the whole corridor: native 0.49 m/px over the
# 37x55 km rectangle is 8.7 gigapixels. A quadtree serves the camera what it
# can actually resolve — coarse nodes when the whole corridor is on screen,
# native nodes only for the handful of nodes you have flown into — so GPU
# residency stays bounded no matter where the camera is.
#
# Nodes are square, anchored at the terrain rectangle's NW corner, side
# root_m / 2**level, each rendered to the same `node_px` texture. So each level
# down doubles resolution at constant cost per node. Levels above
# `full_levels` are baked only near the road centreline: that strip is 6% of
# the rectangle's area but is the entire subject of the simulation, and it is
# what makes native resolution affordable at all.
# ---------------------------------------------------------------------------
NODE_PX = 512


def road_centreline_points(api: str, corridor: str, crs: str, step_m: float = 100.0):
    """Road centrelines as densified (x, y) points in `crs` — the spine the
    high-resolution levels are baked around."""
    rows = fetch_json(f"{api}/corridors/{corridor}/segments")
    lons, lats = [], []
    for r in rows:
        line = r.get("centerline")
        if not line or line.get("type") != "LineString":
            continue
        for lon, lat in line["coordinates"]:
            lons.append(lon)
            lats.append(lat)
    if not lons:
        return np.empty((0, 2))
    xs, ys = warp_transform("EPSG:4326", crs, lons, lats)
    pts = np.column_stack([xs, ys])

    # Densify so the "is this node near the road" test can be a plain
    # point-distance query: vertices alone can sit a kilometre apart on
    # straight runs and would leave gaps in the strip.
    out = [pts[0]]
    for i in range(1, len(pts)):
        a, b = pts[i - 1], pts[i]
        d = float(np.hypot(*(b - a)))
        if d > step_m:
            n = int(d // step_m)
            for k in range(1, n + 1):
                out.append(a + (b - a) * (k / (n + 1)))
        out.append(b)
    return np.asarray(out)


def nodes_near_road(node_centres: np.ndarray, road: np.ndarray, radius: float) -> np.ndarray:
    """Boolean mask of node centres within `radius` of any road point.
    Chunked so a 3k-node x 40k-point cross product never materialises."""
    if road.size == 0:
        return np.ones(len(node_centres), dtype=bool)
    keep = np.zeros(len(node_centres), dtype=bool)
    for i in range(0, len(node_centres), 256):
        block = node_centres[i:i + 256]
        d2 = ((block[:, None, 0] - road[None, :, 0]) ** 2 +
              (block[:, None, 1] - road[None, :, 1]) ** 2)
        keep[i:i + 256] = d2.min(axis=1) <= radius * radius
    return keep


def node_rect(rect: dict, root_m: float, level: int, nx: int, ny: int) -> dict:
    side = root_m / 2**level
    west = rect["west"] + nx * side
    north = rect["north"] - ny * side
    return {"west": west, "east": west + side, "north": north, "south": north - side}


def bake_node(data_dir: Path, crs: str, nr: dict, zoom: int, node_px: int,
              out_path: Path, quality: int) -> bool:
    """Warps one quadtree node from the tile cache. Only the 2-4 tiles per side
    that the node actually touches are opened, so peak memory is a few MB
    however deep the pyramid goes."""
    bbox = rect_lonlat_bbox(nr, crs)
    tx_a, ty_a = lonlat_to_tile_xy(bbox[0], bbox[3], zoom)
    tx_b, ty_b = lonlat_to_tile_xy(bbox[2], bbox[1], zoom)
    tx0, tx1 = int(math.floor(tx_a)), int(math.floor(tx_b))
    ty0, ty1 = int(math.floor(ty_a)), int(math.floor(ty_b))

    width = (tx1 - tx0 + 1) * TILE_PX
    height = (ty1 - ty0 + 1) * TILE_PX
    mosaic = np.zeros((3, height, width), dtype=np.uint8)
    got = False
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            path = tile_cache_path(data_dir, zoom, tx, ty)
            if not path.is_file():
                continue
            try:
                arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
            except (OSError, ValueError):
                continue
            if arr.shape[:2] != (TILE_PX, TILE_PX):
                continue
            y0, x0 = (ty - ty0) * TILE_PX, (tx - tx0) * TILE_PX
            mosaic[:, y0:y0 + TILE_PX, x0:x0 + TILE_PX] = np.transpose(arr, (2, 0, 1))
            got = True
    if not got:
        return False

    src_transform = tile_mercator_transform(zoom, tx0, ty0)
    # Area registration (texel centres half a texel inside the square), unlike
    # the flat drape's point registration. Nodes have to *tile*: adjacent
    # squares must meet exactly and a parent must be the exact union of its
    # four children, which point registration would overlap by one texel and
    # make every derived level drift.
    px = (nr["east"] - nr["west"]) / node_px
    py = (nr["north"] - nr["south"]) / node_px
    dst_transform = Affine(px, 0.0, nr["west"], 0.0, -py, nr["north"])

    out = np.zeros((3, node_px, node_px), dtype=np.uint8)
    for band in range(3):
        reproject(
            source=mosaic[band],
            destination=out[band],
            src_transform=src_transform,
            src_crs="EPSG:3857",
            dst_transform=dst_transform,
            dst_crs=crs,
            resampling=Resampling.lanczos,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".part")
    Image.fromarray(np.transpose(out, (1, 2, 0)), mode="RGB").save(
        tmp, format="JPEG", quality=quality, optimize=True
    )
    tmp.replace(out_path)
    return True


def derive_node(root: Path, level: int, nx: int, ny: int, node_px: int,
                quality: int) -> bool:
    """Builds one coarse node by box-filtering its four children 2:1.

    Coarse levels are *not* fetched from Esri's low zooms. Those are a
    different imagery product (different sensor, vintage and colour balance
    from the high-zoom aerial), so a pyramid sourced that way visibly changes
    palette as you fly in — the terrain appears to shift season mid-zoom.
    Deriving from the deepest tile-sourced level instead makes every level the
    same imagery at a different scale, costs no extra requests, and under area
    registration is an exact 2x2 average with no resampling drift."""
    big = np.zeros((node_px * 2, node_px * 2, 3), dtype=np.uint8)
    found = False
    for dy in (0, 1):
        for dx in (0, 1):
            child = root / str(level + 1) / f"{nx * 2 + dx}_{ny * 2 + dy}.jpg"
            if not child.is_file():
                continue          # quadrant lies off the terrain; never sampled
            try:
                arr = np.asarray(Image.open(child).convert("RGB"), dtype=np.uint8)
            except (OSError, ValueError):
                continue
            if arr.shape[:2] != (node_px, node_px):
                continue
            big[dy * node_px:(dy + 1) * node_px, dx * node_px:(dx + 1) * node_px] = arr
            found = True
    if not found:
        return False

    small = big.reshape(node_px, 2, node_px, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
    out_path = root / str(level) / f"{nx}_{ny}.jpg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".part")
    Image.fromarray(small, mode="RGB").save(tmp, format="JPEG", quality=quality, optimize=True)
    tmp.replace(out_path)
    return True


def bake_pyramid(code: str, api: str, data_dir: Path, size: int, node_px: int,
                 full_levels: int, max_levels: int, strip_m: float, max_zoom: int,
                 workers: int, quality: int, force: bool) -> bool:
    tag = cache_tag(code)
    root = data_dir / "_imagery_cache" / tag
    manifest_path = data_dir / "_imagery_cache" / f"{tag}.pyramid.json"
    # Only a *complete* manifest means there's nothing to do. A partial one is
    # an interrupted run to be resumed, not a finished pyramid.
    if manifest_path.is_file() and not force:
        try:
            if json.loads(manifest_path.read_text(encoding="utf-8")).get("complete"):
                print(f"[{code}] pyramid already baked — use --force to redo")
                return True
        except (OSError, json.JSONDecodeError):
            pass
        print(f"[{code}] resuming a partial pyramid…")

    def write_manifest(levels_so_far, keys_so_far, complete):
        """Publishes what is baked *so far*.

        Called after every level, not just at the end. A pyramid is usable at
        any depth — the viewer refines only where children exist — so an
        interrupted run should still leave a working drape rather than a
        directory of orphaned nodes that nothing indexes. Written atomically
        so a kill mid-write can't leave the backend parsing half a file."""
        payload = {
            "tag": tag, "code": code, "source": SOURCE_NAME,
            "crs": crs, "proj_rect": rect, "root_size_m": root_m,
            "node_px": node_px,
            "levels": sorted(levels_so_far, key=lambda l: l["level"]),
            "full_levels": full_levels, "strip_m": strip_m,
            "nodes": sorted(keys_so_far),
            "complete": complete,
            "baked_at": datetime.now(timezone.utc).isoformat(),
        }
        tmp = manifest_path.with_suffix(".part")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(manifest_path)

    print(f"[{code}] reading terrain meta…")
    meta = fetch_json(meta_url(api, code, size))
    crs, rect = meta["crs"], meta["proj_rect"]
    extent_x = rect["east"] - rect["west"]
    extent_y = rect["north"] - rect["south"]
    # Square root node anchored NW, sized to the long axis: nodes stay square
    # (so a level is one resolution everywhere) and those falling entirely off
    # the rectangle are simply never baked.
    root_m = max(extent_x, extent_y)
    centre_lat = (rect_lonlat_bbox(rect, crs)[1] + rect_lonlat_bbox(rect, crs)[3]) / 2

    road = np.empty((0, 2))
    if code.startswith("corridor:") and full_levels < max_levels:
        road = road_centreline_points(api, code.split(":", 1)[1], crs)
        print(f"[{code}] road spine: {len(road)} points, strip radius {strip_m:.0f} m")

    levels_meta = []
    node_keys: list[str] = []
    # Tile-sourced levels only: `full_levels` is the deepest level covering the
    # whole rectangle, anything below it follows the road strip. Everything
    # coarser than `full_levels` is derived afterwards.
    for level in range(full_levels, max_levels + 1):
        side = root_m / 2**level
        res = side / (node_px - 1)
        # Nearest zoom in log space, not the next one up. Levels land between
        # zooms (L6 wants 1.70 m/px; z16 is 1.95, z17 is 0.98), and rounding up
        # would fetch four times the tiles to gain a 15% upsample that no
        # 512 px node can show. Rounding down keeps the whole-rectangle level
        # on z16 — 8.5k tiles instead of 33k.
        ideal = math.log2(EARTH_CIRC * math.cos(math.radians(centre_lat)) / (TILE_PX * res))
        zoom = max(MIN_ZOOM, min(max_zoom, round(ideal)))

        nx_max = math.ceil(extent_x / side)
        ny_max = math.ceil(extent_y / side)
        candidates = [(nx, ny) for ny in range(ny_max) for nx in range(nx_max)]
        if level > full_levels and road.size:
            centres = np.array([
                [rect["west"] + (nx + 0.5) * side, rect["north"] - (ny + 0.5) * side]
                for nx, ny in candidates
            ])
            # Half-diagonal so a node whose *corner* clips the strip is kept.
            mask = nodes_near_road(centres, road, strip_m + side * 0.7071)
            candidates = [c for c, keep in zip(candidates, mask) if keep]
        if not candidates:
            continue

        # Fetch every tile this level needs up front, deduplicated across nodes.
        needed = set()
        for nx, ny in candidates:
            nr = node_rect(rect, root_m, level, nx, ny)
            bbox = rect_lonlat_bbox(nr, crs)
            tx_a, ty_a = lonlat_to_tile_xy(bbox[0], bbox[3], zoom)
            tx_b, ty_b = lonlat_to_tile_xy(bbox[2], bbox[1], zoom)
            for tx in range(int(tx_a), int(tx_b) + 1):
                for ty in range(int(ty_a), int(ty_b) + 1):
                    needed.add((tx, ty))
        missing = [(tx, ty) for tx, ty in sorted(needed)
                   if not tile_cache_path(data_dir, zoom, tx, ty).is_file()]
        print(f"[{code}] L{level}: {len(candidates)} nodes @ {res:.2f} m/px "
              f"(z{zoom}, {len(needed)} tiles, {len(missing)} to fetch)")
        if missing:
            done = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(fetch_tile, data_dir, zoom, tx, ty) for tx, ty in missing]
                for f in futs:
                    f.result()
                    done += 1
                    if done % 100 == 0 or done == len(missing):
                        print(f"    tiles {done}/{len(missing)}", end="\r", flush=True)
            print()

        # Resume: a node already on disk is finished work. These runs are long
        # enough to be interrupted routinely, and re-warping thousands of
        # finished nodes costs as much as the fetch did.
        baked = 0
        todo = []
        for nx, ny in candidates:
            out = root / str(level) / f"{nx}_{ny}.jpg"
            if out.is_file() and not force:
                node_keys.append(f"{level}/{nx}/{ny}")
                baked += 1
            else:
                todo.append((nx, ny))
        if baked:
            print(f"    {baked} nodes already baked, {len(todo)} to go")

        with ThreadPoolExecutor(max_workers=max(1, workers // 2)) as pool:
            futs = {
                pool.submit(
                    bake_node, data_dir, crs, node_rect(rect, root_m, level, nx, ny),
                    zoom, node_px, root / str(level) / f"{nx}_{ny}.jpg", quality,
                ): (nx, ny)
                for nx, ny in todo
            }
            for fut, (nx, ny) in futs.items():
                if fut.result():
                    node_keys.append(f"{level}/{nx}/{ny}")
                    baked += 1
                if baked % 200 == 0:
                    print(f"    nodes {baked}/{len(candidates)}", end="\r", flush=True)
        print(f"    nodes {baked}/{len(candidates)} baked")
        levels_meta.append({
            "level": level, "node_size_m": side, "resolution_m": res,
            "zoom": zoom, "count": baked, "source": f"z{zoom}",
            "coverage": "full" if level <= full_levels or not road.size else "road_strip",
        })
        write_manifest(levels_meta, node_keys, complete=False)

    # Coarse levels, derived 2:1 from the level below rather than fetched.
    for level in range(full_levels - 1, -1, -1):
        side = root_m / 2**level
        res = side / node_px
        nx_max = math.ceil(extent_x / side)
        ny_max = math.ceil(extent_y / side)
        baked = 0
        for ny in range(ny_max):
            for nx in range(nx_max):
                out = root / str(level) / f"{nx}_{ny}.jpg"
                if out.is_file() and not force:
                    node_keys.append(f"{level}/{nx}/{ny}")
                    baked += 1
                elif derive_node(root, level, nx, ny, node_px, quality):
                    node_keys.append(f"{level}/{nx}/{ny}")
                    baked += 1
        print(f"[{code}] L{level}: {baked} nodes @ {res:.2f} m/px (derived from L{level + 1})")
        levels_meta.append({
            "level": level, "node_size_m": side, "resolution_m": res,
            "zoom": None, "count": baked, "source": f"derived from L{level + 1}",
            "coverage": "full",
        })
        write_manifest(levels_meta, node_keys, complete=False)
    levels_meta.sort(key=lambda l: l["level"])

    if not node_keys:
        print(f"[{code}] ERROR: no nodes baked")
        return False

    write_manifest(levels_meta, node_keys, complete=True)

    total_mb = sum(p.stat().st_size for p in root.rglob("*.jpg")) / 1e6
    print(f"[{code}] pyramid: {len(node_keys)} nodes, {total_mb:.0f} MB, "
          f"finest {levels_meta[-1]['resolution_m']:.2f} m/px\n")
    return True


def list_segment_codes(api: str, corridor: str) -> list[str]:
    rows = fetch_json(f"{api}/corridors/{corridor}/segments")
    codes = []
    for r in rows:
        code = r.get("aoi_code") or r.get("code")
        if code:
            codes.append(code)
    return codes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", action="append", default=[],
                    help="AOI code, or 'corridor:<corridor_code>'. Repeatable.")
    ap.add_argument("--all-segments", metavar="CORRIDOR", nargs="?",
                    const="thakot_dasu_kkh",
                    help="bake every segment of a corridor (hundreds of thousands of tiles)")
    ap.add_argument("--api", default="http://localhost:8001", help="backend base URL")
    ap.add_argument("--data-dir", default="data", help="host path bind-mounted at /data")
    ap.add_argument("--size", type=int, default=0,
                    help="terrain grid size to register against "
                         "(default: 1024 for corridors, 512 for AOIs — matches the viewer)")
    ap.add_argument("--max-px", type=int, default=8192,
                    help="drape long side in pixels (default 8192; GPUs cap at 16384 "
                         "and an 8192 RGBA decode is already ~270 MB in the browser)")
    ap.add_argument("--max-zoom", type=int, default=DEFAULT_MAX_ZOOM)
    ap.add_argument("--workers", type=int, default=8, help="parallel tile downloads")
    ap.add_argument("--quality", type=int, default=90, help="output JPEG quality")
    ap.add_argument("--force", action="store_true", help="re-bake even if cached")
    ap.add_argument("--pyramid", action="store_true",
                    help="bake the LOD quadtree instead of a single flat drape")
    ap.add_argument("--node-px", type=int, default=NODE_PX,
                    help="pyramid node texture size (default 512)")
    ap.add_argument("--full-levels", type=int, default=6,
                    help="deepest level covering the whole rectangle, and the coarsest "
                         "level sourced from tiles (default 6 ~ 1.7 m/px from z16). "
                         "Coarser levels are derived 2:1 from it")
    ap.add_argument("--max-levels", type=int, default=8,
                    help="deepest level baked at all (default 8 ~ 0.42 m/px, Esri native)")
    ap.add_argument("--strip-m", type=float, default=2500.0,
                    help="half-width of the road strip that gets the sub-metre levels. "
                         "1 km leaves a visible quality cliff across the valley at a "
                         "900 m camera, which already resolves L8")
    args = ap.parse_args()

    api = args.api.rstrip("/")
    data_dir = Path(args.data_dir).resolve()
    if not data_dir.is_dir():
        print(f"ERROR: data dir {data_dir} does not exist")
        return 2

    codes = list(args.code)
    if args.all_segments:
        try:
            codes.extend(list_segment_codes(api, args.all_segments))
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as err:
            print(f"ERROR: could not list segments ({err})")
            return 2
    if not codes:
        codes = ["corridor:thakot_dasu_kkh"]

    failures = []
    for code in codes:
        size = args.size or (1024 if code.startswith("corridor:") else 512)
        try:
            if args.pyramid:
                ok = bake_pyramid(code, api, data_dir, size, args.node_px,
                                  args.full_levels, args.max_levels, args.strip_m,
                                  args.max_zoom, args.workers, args.quality, args.force)
            else:
                ok = bake(code, api, data_dir, size, args.max_px,
                          args.max_zoom, args.workers, args.quality, args.force)
            if not ok:
                failures.append(code)
        except KeyboardInterrupt:
            print("\ninterrupted — cached tiles are kept, re-run to resume")
            return 130
        except Exception as err:                     # noqa: BLE001 - one bad AOI must not kill a batch
            print(f"[{code}] ERROR: {type(err).__name__}: {err}")
            failures.append(code)

    if failures:
        print(f"failed: {', '.join(failures)}")
        return 1
    print("all bakes complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
