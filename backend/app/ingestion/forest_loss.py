"""Hansen Global Forest Change adapter -- public Google Cloud Storage bucket,
no auth required, tiled 10x10 degrees and labeled by each tile's north-west
corner (e.g. "40N_070E" covers lat [30,40) x lon [70,80)). Two bands per
tile: `treecover2000` (0-100% canopy cover as of year 2000, the fixed
baseline every version of this dataset uses) and `lossyear` (0 = no loss
observed; 1-N = loss detected in year 2000+N).

NOT live-verified against a real GCS listing in this session -- the URL
template below follows Hansen GFC's long-standing, publicly documented
tiling/naming convention (unchanged across dataset versions since v1.0), but
per this codebase's own verification discipline (see gem_faults.py's
"live-verified" language), this should be confirmed against a real fetch
before the first production run, not assumed correct from memory.

Runs once per AOI boundary (like land_cover.py/copernicus_dem.py) -- forest
loss history for a fixed polygon doesn't change on a daily cron; re-run
manually if a newer Hansen GFC version is released."""

import math
from datetime import date, datetime, timezone

import numpy as np
from geoalchemy2.shape import to_shape
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.raster_io import read_window
from app.db.models.aoi import AOI
from app.db.models.metrics import ForestLossMetric
from app.db.session import get_sessionmaker
from app.ingestion.common import run_for_active_aois

SOURCE_VERSION = "hansen_gfc_v1.11_2023"
RESOLUTION_M = 30.0
BASELINE_YEAR = 2000  # lossyear pixel value N means loss detected in BASELINE_YEAR + N
DEFAULT_LOOKBACK_YEARS = 10

TILE_URL_TEMPLATE = (
    "https://storage.googleapis.com/earthenginepartners-hansen/"
    "GFC-2023-v1.11/Hansen_GFC-2023-v1.11_{band}_{tile_label}.tif"
)


def _tile_label(lat_south: int, lon_west: int) -> str:
    lat_north = lat_south + 10
    lat_label = f"{lat_north:02d}N" if lat_north >= 0 else f"{-lat_north:02d}S"
    lon_label = f"{lon_west:03d}E" if lon_west >= 0 else f"{-lon_west:03d}W"
    return f"{lat_label}_{lon_label}"


def tiles_covering_bbox(min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> list[str]:
    """Hansen GFC tiles are 10-degree cells labeled by their NW corner."""
    lat0 = math.floor(min_lat / 10) * 10
    lat1 = math.floor(max_lat / 10) * 10
    lon0 = math.floor(min_lon / 10) * 10
    lon1 = math.floor(max_lon / 10) * 10
    labels = []
    for lat_south in range(lat0, lat1 + 1, 10):
        for lon_west in range(lon0, lon1 + 1, 10):
            labels.append(_tile_label(lat_south, lon_west))
    return labels


def baseline_tree_cover_pct(treecover_pixels: np.ndarray) -> float:
    """Mean year-2000 canopy cover percentage over valid pixels. All values
    0-100 are valid (0 = genuinely no tree cover, not nodata) -- there is no
    nodata value to exclude for this band."""
    if treecover_pixels.size == 0:
        raise ValueError("empty treecover2000 window -- no pixels in this AOI")
    return float(np.mean(treecover_pixels))


def cumulative_loss_pct_within_lookback(
    lossyear_pixels: np.ndarray, lookback_years: int, reference_year: int
) -> float:
    """Fraction of pixels (as a percentage) whose recorded loss year falls
    within [reference_year - lookback_years, reference_year]. 0 (no loss)
    is excluded, matching the dataset's own semantics -- it is not a valid
    "loss in year BASELINE_YEAR" value."""
    if lossyear_pixels.size == 0:
        raise ValueError("empty lossyear window -- no pixels in this AOI")
    min_year_offset = (reference_year - lookback_years) - BASELINE_YEAR
    max_year_offset = reference_year - BASELINE_YEAR
    loss_mask = (lossyear_pixels > 0) & (lossyear_pixels >= min_year_offset) & (lossyear_pixels <= max_year_offset)
    return float(100.0 * np.count_nonzero(loss_mask) / lossyear_pixels.size)


def _aoi_bbox(aoi: AOI) -> tuple[float, float, float, float]:
    return to_shape(aoi.boundary).bounds


async def fetch_forest_loss_for_aoi(
    db: AsyncSession, aoi: AOI, lookback_years: int = DEFAULT_LOOKBACK_YEARS, reference_year: int | None = None
) -> ForestLossMetric:
    bbox = _aoi_bbox(aoi)
    reference_year = reference_year or date.today().year
    tile_labels = tiles_covering_bbox(*bbox)
    if not tile_labels:
        raise ValueError(f"no Hansen GFC tile found covering AOI '{aoi.code}' bbox {bbox}")

    treecover_windows: list[np.ndarray] = []
    lossyear_windows: list[np.ndarray] = []
    for label in tile_labels:
        treecover_url = TILE_URL_TEMPLATE.format(band="treecover2000", tile_label=label)
        lossyear_url = TILE_URL_TEMPLATE.format(band="lossyear", tile_label=label)
        tc_array, _, _ = read_window(treecover_url, bbox)
        ly_array, _, _ = read_window(lossyear_url, bbox)
        if tc_array.size:
            treecover_windows.append(tc_array)
        if ly_array.size:
            lossyear_windows.append(ly_array)

    if not treecover_windows or not lossyear_windows:
        raise ValueError(f"no valid Hansen GFC pixels found for AOI '{aoi.code}' bbox {bbox}")

    treecover_pixels = np.concatenate([a.ravel() for a in treecover_windows])
    lossyear_pixels = np.concatenate([a.ravel() for a in lossyear_windows])

    now = datetime.now(timezone.utc)
    metric = ForestLossMetric(
        aoi_id=aoi.id,
        source_version=SOURCE_VERSION,
        baseline_tree_cover_pct=baseline_tree_cover_pct(treecover_pixels),
        cumulative_loss_pct_within_lookback=cumulative_loss_pct_within_lookback(
            lossyear_pixels, lookback_years, reference_year
        ),
        lookback_years=lookback_years,
        resolution_m=RESOLUTION_M,
        fetched_at=now,
    )
    db.add(metric)
    await db.commit()
    await db.refresh(metric)
    return metric


async def fetch_forest_loss_for_all_active_aois() -> dict[str, dict]:
    async def _one(db, aoi):
        lookback_years = aoi.config_snapshot["data_sources"]["forest_loss"].get(
            "lookback_years", DEFAULT_LOOKBACK_YEARS
        )
        metric = await fetch_forest_loss_for_aoi(db, aoi, lookback_years=lookback_years)
        return {
            "baseline_tree_cover_pct": metric.baseline_tree_cover_pct,
            "cumulative_loss_pct_within_lookback": metric.cumulative_loss_pct_within_lookback,
            "lookback_years": metric.lookback_years,
        }

    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        return await run_for_active_aois(db, "forest_loss", _one)
