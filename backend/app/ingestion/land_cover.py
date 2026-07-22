"""ESA WorldCover 10m adapter — free, no API key required, but assets are
hosted on Azure Blob Storage behind Microsoft Planetary Computer's SAS-token
signing service (`planetary_computer.sign()` — a public, free, no-account
signing endpoint; verified live that unsigned requests get HTTP 409).
Fetched via STAC search (same `pystac_client` dependency already used for
Sentinel in ingestion/sentinel_stac.py) against Planetary Computer's catalog,
then a small window is read over the AOI boundary (not the whole ~150MB
3-degree tile) using the existing `core/raster_io.py::read_window` helper.

Real class codes verified live for this corridor (matches the official
ESA WorldCover v200 legend exactly): {10,20,30,40,50,60,70,80,100} present;
90 (herbaceous wetland) and 95 (mangroves) are valid codes but weren't
present in this mountainous corridor's window.

Runs once per AOI boundary (like copernicus_dem.py/soilgrids.py) — land
cover for a fixed polygon doesn't change on a daily cron."""

from datetime import datetime, timezone

import numpy as np
import planetary_computer
from geoalchemy2.shape import to_shape
from pystac_client import Client
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.raster_io import read_window
from app.db.models.aoi import AOI
from app.db.models.metrics import LandCoverMetric
from app.db.session import get_sessionmaker
from app.ingestion.common import run_for_active_aois

PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "esa-worldcover"
SOURCE_VERSION = "esa_worldcover_v200_2021"
RESOLUTION_M = 10.0
NODATA = 0

# Official ESA WorldCover v200 class legend.
CLASS_LABELS = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare / sparse vegetation",
    70: "Snow and ice",
    80: "Permanent water bodies",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen",
}


def class_histogram(pixels: np.ndarray) -> dict[int, int]:
    """Real pixel counts per class code, excluding nodata. Returns string
    keys (JSONB-friendly) mapping to raw counts, not areas -- callers
    convert to area using the caller's own pixel resolution if needed."""
    valid = pixels[pixels != NODATA]
    unique, counts = np.unique(valid, return_counts=True)
    return {int(code): int(count) for code, count in zip(unique.tolist(), counts.tolist())}


def dominant_class(histogram: dict[int, int]) -> tuple[int, str]:
    if not histogram:
        raise ValueError("empty class histogram -- no valid land cover pixels in this AOI window")
    code = max(histogram, key=histogram.get)
    return code, CLASS_LABELS.get(code, f"Unknown class {code}")


def _aoi_bbox(aoi: AOI) -> tuple[float, float, float, float]:
    return to_shape(aoi.boundary).bounds


async def fetch_land_cover_for_aoi(db: AsyncSession, aoi: AOI) -> LandCoverMetric:
    bbox = _aoi_bbox(aoi)
    client = Client.open(PC_STAC_URL)
    search = client.search(collections=[COLLECTION], bbox=bbox)
    items = list(search.items())
    if not items:
        raise ValueError(f"no ESA WorldCover tile found covering AOI '{aoi.code}' bbox {bbox}")

    # Prefer the newest real vintage (v200/2021 over v100/2020) if both cover this tile.
    item = sorted(items, key=lambda i: i.id, reverse=True)[0]
    signed_href = planetary_computer.sign(item.assets["map"].href)

    array, _transform, _crs = read_window(signed_href, bbox)
    histogram = class_histogram(array)
    code, label = dominant_class(histogram)

    now = datetime.now(timezone.utc)
    land_cover = LandCoverMetric(
        aoi_id=aoi.id,
        source_version=SOURCE_VERSION,
        dominant_class_code=code,
        dominant_class_label=label,
        class_histogram={str(k): v for k, v in histogram.items()},
        resolution_m=RESOLUTION_M,
        fetched_at=now,
    )
    db.add(land_cover)
    await db.commit()
    await db.refresh(land_cover)
    return land_cover


async def fetch_land_cover_for_all_active_aois() -> dict[str, dict]:
    async def _one(db, aoi):
        land_cover = await fetch_land_cover_for_aoi(db, aoi)
        return {
            "dominant_class_code": land_cover.dominant_class_code,
            "dominant_class_label": land_cover.dominant_class_label,
            "class_histogram": land_cover.class_histogram,
        }

    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        return await run_for_active_aois(db, "land_cover", _one)
