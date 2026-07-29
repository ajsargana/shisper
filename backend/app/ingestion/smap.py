"""NASA SMAP L3 (SPL3SMP_E, 9km EASE-Grid 2.0) soil moisture adapter — real
near-real-time soil moisture via NASA Earthdata (CMR search + earthaccess's
*lazy* remote-read, deliberately not a full file download). Verified live:
the full global granule is ~637MB across ~50 science variables (brightness
temperatures, vegetation opacity, roughness, etc.); `earthaccess.open()` +
h5py's partial-read support let us fetch only the 3 needed 2D arrays
(soil_moisture, latitude, longitude, ~25MB each) instead of the whole file.

EASE-Grid 2.0 is an equal-area projection, not a simple regular lat/lon
grid -- latitude/longitude are themselves full 2D arrays (verified live:
shape (1624, 3856), matching soil_moisture's own shape), so finding the
nearest cell needs a real 2D nearest-neighbor search, not the 1D index
lookup that works for GPM/ERA5's regular grids.

A separate, much sparser 3km SMAP+Sentinel-1 combined product
(SPL2SMAP_S) exists and is a real future upgrade for specific high-res
snapshots, but live testing showed only ~2 coincident overpasses in 30 days
for this corridor -- not a substitute for this daily 9km series, so it's
deliberately not implemented here (see docs/landslide_corridor_architecture.md)."""

import asyncio
from datetime import datetime, timedelta, timezone

import numpy as np
from sqlalchemy import select

from app.config import get_settings
from app.core.geo import aoi_representative_point
from app.db.models.metrics import SoilMoistureMetric
from app.db.session import get_sessionmaker
from app.ingestion.common import active_aois_for_source

SHORT_NAME = "SPL3SMP_E"
VERSION = "006"
SOURCE = "smap_9km"
RESOLUTION_KM = 9.0
# The real fill sentinel found in the live file's soil_moisture dataset.
FILL_VALUE = -9999.0
LOOKBACK_DAYS = 5


def _ensure_earthdata_env() -> None:
    """See gpm_imerg.py's identical helper -- earthaccess's 'environment'
    login strategy reads os.environ directly; the app's own Settings loads
    .env via pydantic-settings without necessarily populating os.environ."""
    import os

    settings = get_settings()
    os.environ.setdefault("EARTHDATA_USERNAME", settings.earthdata_username)
    os.environ.setdefault("EARTHDATA_PASSWORD", settings.earthdata_password)


def _nearest_soil_moisture(group, lat: float, lon: float, soil_moisture_key: str) -> float | None:
    lat_grid = group["latitude"][:]
    lon_grid = group["longitude"][:]
    dist_sq = (lat_grid - lat) ** 2 + (lon_grid - lon) ** 2
    row, col = np.unravel_index(np.argmin(dist_sq), dist_sq.shape)
    value = float(group[soil_moisture_key][row, col])
    if value <= FILL_VALUE + 1.0:
        return None
    return value


def _search_and_open_day(day: datetime, bbox: tuple[float, float, float, float]):
    """Synchronous (earthaccess/h5py have no native async API) -- run via
    asyncio.to_thread so it doesn't block the event loop. Returns an open
    h5py.File (lazy remote handle) or None if no granule covers `bbox` for
    this day -- the caller reuses this single handle for every AOI that
    needs this day, rather than every AOI opening its own."""
    import earthaccess
    import h5py

    _ensure_earthdata_env()
    auth = earthaccess.login(strategy="environment")
    if not auth.authenticated:
        return None

    start = day.strftime("%Y-%m-%d")
    end = (day + timedelta(days=1)).strftime("%Y-%m-%d")
    results = earthaccess.search_data(
        short_name=SHORT_NAME, version=VERSION, temporal=(start, end), bounding_box=bbox
    )
    if not results:
        return None

    # earthaccess.open() (not .download()) returns a lazy, authenticated
    # file-like handle -- h5py then only fetches the byte ranges it actually
    # reads, not the whole remote file.
    file_handles = earthaccess.open(results[:1])
    return h5py.File(file_handles[0], "r")


def _extract_from_open_day(f, lat: float, lon: float) -> float | None:
    for group_name, sm_key in (
        ("Soil_Moisture_Retrieval_Data_AM", "soil_moisture"),
        ("Soil_Moisture_Retrieval_Data_PM", "soil_moisture_pm"),
    ):
        if group_name not in f or sm_key not in f[group_name]:
            continue
        value = _nearest_soil_moisture(f[group_name], lat, lon, sm_key)
        if value is not None:
            return value
    return None


async def ingest_smap_for_all_active_aois() -> dict[str, dict]:
    """Loops real days on the outer level and AOIs on the inner level (the
    reverse of most other ingestion modules here) so a single real granule
    -- and its ~25MB latitude/longitude EASE-Grid arrays, identical for
    every AOI on a given day -- is opened and read once per day, not once
    per (AOI, day). Live-verified this was the dominant cost: a
    100+-segment corridor's naive per-AOI loop reopened the same remote
    granule and re-read the same lat/lon grids up to 100+ times for the
    exact same day (the first AOI alone took ~10 minutes)."""
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        aois = await active_aois_for_source(db, "smap")

    aoi_points = {aoi.id: aoi_representative_point(aoi) for aoi in aois}
    results: dict[str, dict] = {aoi.code: {"new_observations": 0, "days_checked": 0, "errors": []} for aoi in aois}

    if not aois:
        return results

    lats = [p[0] for p in aoi_points.values()]
    lons = [p[1] for p in aoi_points.values()]
    shared_bbox = (min(lons) - 0.5, min(lats) - 0.5, max(lons) + 0.5, max(lats) + 0.5)

    now = datetime.now(timezone.utc)
    for offset in range(1, LOOKBACK_DAYS + 1):
        day = (now - timedelta(days=offset)).replace(hour=0, minute=0, second=0, microsecond=0)

        async with sessionmaker() as db:
            needed_aois = []
            for aoi in aois:
                existing = await db.execute(
                    select(SoilMoistureMetric).where(
                        SoilMoistureMetric.aoi_id == aoi.id,
                        SoilMoistureMetric.source == SOURCE,
                        SoilMoistureMetric.observed_at == day,
                    )
                )
                if existing.scalar_one_or_none() is None:
                    needed_aois.append(aoi)

        if not needed_aois:
            continue

        try:
            day_file = await asyncio.to_thread(_search_and_open_day, day, shared_bbox)
        except Exception as exc:  # noqa: BLE001 -- surfaced in results, not silently swallowed
            for aoi in needed_aois:
                results[aoi.code]["days_checked"] += 1
                results[aoi.code]["errors"].append(f"{day.date()}: {exc}")
            continue

        for aoi in needed_aois:
            results[aoi.code]["days_checked"] += 1

        if day_file is None:
            continue

        async with sessionmaker() as db:
            for aoi in needed_aois:
                lat, lon = aoi_points[aoi.id]
                try:
                    value = await asyncio.to_thread(_extract_from_open_day, day_file, lat, lon)
                except Exception as exc:  # noqa: BLE001
                    results[aoi.code]["errors"].append(f"{day.date()}: {exc}")
                    continue
                if value is None:
                    continue
                db.add(
                    SoilMoistureMetric(
                        aoi_id=aoi.id,
                        source=SOURCE,
                        observed_at=day,
                        soil_moisture_m3m3=value,
                        resolution_km=RESOLUTION_KM,
                        computed_at=now,
                    )
                )
                results[aoi.code]["new_observations"] += 1
            await db.commit()
        day_file.close()

    return results


async def poll_smap(ctx) -> dict[str, dict]:
    results = await ingest_smap_for_all_active_aois()
    # Same failure-swallowing shape as the other pollers (see
    # raise_if_all_failed) but SMAP's result dict carries a per-AOI "errors"
    # list instead of a single "error" string, so it needs its own check:
    # every AOI attempted a day and got zero observations with at least one
    # error means the whole poll failed (e.g. Earthdata auth/outage), and
    # that must not read as a normal "nothing new today" success to arq.
    if results and all(
        r["days_checked"] > 0 and r["new_observations"] == 0 and r["errors"]
        for r in results.values()
    ):
        sample = next(iter(results.values()))["errors"][0]
        raise RuntimeError(f"smap ingest failed for all {len(results)} AOI(s): {sample}")
    return results
