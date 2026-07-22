"""NASA GPM IMERG adapter — real near-real-time precipitation via NASA
Earthdata (CMR search + earthaccess authenticated download). Uses
GPM_3IMERGDE (Early Run, ~1 day latency) rather than the Final Run
(GPM_3IMERGDF) -- live testing showed Final Run lags real-time by well over
a year, unusable for hazard monitoring. Requires EARTHDATA_USERNAME/PASSWORD
plus a one-time GES DISC EULA acceptance on the user's Earthdata profile
(https://urs.earthdata.nasa.gov -> Profile -> Applications -> approve "NASA
GESDISC DATA ARCHIVE") -- without that acceptance, downloads fail with
EulaNotAccepted regardless of valid credentials.

Stored as a WeatherObservation row (source="gpm_imerg") alongside
Open-Meteo's own observations for the same AOI -- rainfall_analysis
explicitly sums only source="open_meteo" to avoid double-counting; GPM here
is a real, independently queryable cross-validation source, not blended
into the primary cumulative-rainfall figures by default."""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.geo import aoi_representative_point
from app.db.models.aoi import AOI
from app.db.models.weather import WeatherObservation
from app.db.session import get_sessionmaker
from app.ingestion.common import active_aois_for_source

SHORT_NAME = "GPM_3IMERGDE"
VERSION = "07"
SOURCE = "gpm_imerg"
# The real fill sentinel found in the live file's _FillValue attribute.
FILL_VALUE = -9999.9
LOOKBACK_DAYS = 5


def _ensure_earthdata_env() -> None:
    """earthaccess's 'environment' login strategy reads os.environ directly;
    the app's own Settings loads .env via pydantic-settings, which doesn't
    necessarily populate os.environ (only true inside docker-compose, which
    injects env_file vars at the container level). Set both explicitly so
    this works the same way in-container and in local/dev processes."""
    import os

    settings = get_settings()
    os.environ.setdefault("EARTHDATA_USERNAME", settings.earthdata_username)
    os.environ.setdefault("EARTHDATA_PASSWORD", settings.earthdata_password)


def _login():
    import earthaccess

    _ensure_earthdata_env()
    return earthaccess.login(strategy="environment")


def _search_and_download(day: datetime, bbox: tuple[float, float, float, float], out_dir: Path) -> Path | None:
    """Synchronous (earthaccess has no native async API) -- run via
    asyncio.to_thread so it doesn't block the event loop."""
    import earthaccess

    auth = _login()
    if not auth.authenticated:
        return None

    start = day.strftime("%Y-%m-%d")
    end = (day + timedelta(days=1)).strftime("%Y-%m-%d")
    results = earthaccess.search_data(
        short_name=SHORT_NAME, version=VERSION, temporal=(start, end), bounding_box=bbox
    )
    if not results:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    files = earthaccess.download(results[:1], str(out_dir))
    if not files:
        return None
    return Path(files[0])


def _extract_precip_mm(nc4_path: Path, lat: float, lon: float) -> float | None:
    with h5py.File(nc4_path, "r") as f:
        lons = f["lon"][:]
        lats = f["lat"][:]
        lon_idx = int(np.argmin(np.abs(lons - lon)))
        lat_idx = int(np.argmin(np.abs(lats - lat)))
        value = float(f["precipitation"][0, lon_idx, lat_idx])
    if value <= FILL_VALUE + 1.0:
        return None
    return value


async def ingest_gpm_for_aoi(db: AsyncSession, aoi: AOI) -> dict:
    settings = get_settings()
    lat, lon = aoi_representative_point(aoi)
    bbox = (lon - 0.5, lat - 0.5, lon + 0.5, lat + 0.5)

    now = datetime.now(timezone.utc)
    new_observations = 0
    days_checked = 0
    errors: list[str] = []

    for offset in range(1, LOOKBACK_DAYS + 1):
        day = (now - timedelta(days=offset)).replace(hour=0, minute=0, second=0, microsecond=0)
        existing = await db.execute(
            select(WeatherObservation).where(
                WeatherObservation.aoi_id == aoi.id,
                WeatherObservation.source == SOURCE,
                WeatherObservation.observed_at == day,
            )
        )
        if existing.scalar_one_or_none() is not None:
            continue

        days_checked += 1
        # Shared across every AOI, not per-AOI: a single real GPM IMERG
        # granule covers a wide area (0.5 deg is a small fraction of one
        # granule's real coverage), so a 100+-segment corridor's AOIs
        # overwhelmingly share the same day's granule -- verified live this
        # was downloading ~30MB per AOI per day (up to ~15GB redundant
        # across a full corridor run) before this fix, same root cause as
        # copernicus_dem.py's identical bug.
        out_dir = Path(settings.data_dir) / "_gpm_cache" / "raw"
        try:
            nc4_path = await asyncio.to_thread(_search_and_download, day, bbox, out_dir)
        except Exception as exc:  # noqa: BLE001 -- surfaced in results, not silently swallowed
            errors.append(f"{day.date()}: {exc}")
            continue
        if nc4_path is None:
            continue

        precip_mm = _extract_precip_mm(nc4_path, lat, lon)
        db.add(
            WeatherObservation(
                aoi_id=aoi.id,
                source=SOURCE,
                observed_at=day,
                precipitation_mm=precip_mm,
                raw={"granule_file": nc4_path.name, "short_name": SHORT_NAME, "version": VERSION},
            )
        )
        new_observations += 1

    await db.commit()
    return {
        "new_observations": new_observations,
        "days_checked": days_checked,
        "errors": errors,
    }


async def ingest_gpm_for_all_active_aois() -> dict[str, dict]:
    """One GPM granule download per day for the WHOLE corridor, then extract
    each segment's pixel from that shared file -- instead of downloading a
    ~30MB granule per segment per day (up to ~15GB of redundant transfer over
    a full 100+-segment corridor). A single IMERG granule's real footprint far
    exceeds any one segment's 0.5deg box, so all segments share it.

    Mirrors smap.py's session discipline: never hold a DB session open across
    the earthaccess download (this environment drops idle pooled connections
    within ~20s); open short-lived sessions for the existence check and the
    persist, with the network download in between holding none."""
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        aois = await active_aois_for_source(db, "gpm")
    if not aois:
        return {}

    settings = get_settings()
    aoi_points = {aoi.id: aoi_representative_point(aoi) for aoi in aois}
    lats = [p[0] for p in aoi_points.values()]
    lons = [p[1] for p in aoi_points.values()]
    shared_bbox = (min(lons) - 0.5, min(lats) - 0.5, max(lons) + 0.5, max(lats) + 0.5)
    out_dir = Path(settings.data_dir) / "_gpm_cache" / "raw"
    now = datetime.now(timezone.utc)
    results: dict[str, dict] = {
        aoi.code: {"new_observations": 0, "days_checked": 0, "errors": []} for aoi in aois
    }

    for offset in range(1, LOOKBACK_DAYS + 1):
        day = (now - timedelta(days=offset)).replace(hour=0, minute=0, second=0, microsecond=0)

        # Which segments still lack this day (short-lived session, closed before download).
        async with sessionmaker() as db:
            needed = []
            for aoi in aois:
                existing = await db.execute(
                    select(WeatherObservation).where(
                        WeatherObservation.aoi_id == aoi.id,
                        WeatherObservation.source == SOURCE,
                        WeatherObservation.observed_at == day,
                    )
                )
                if existing.scalar_one_or_none() is None:
                    needed.append(aoi)
        if not needed:
            continue

        try:
            nc4_path = await asyncio.to_thread(_search_and_download, day, shared_bbox, out_dir)
        except Exception as exc:  # noqa: BLE001 -- surfaced per-AOI, not swallowed
            for aoi in needed:
                results[aoi.code]["errors"].append(f"{day.date()}: {exc}")
            continue
        if nc4_path is None:
            continue

        async with sessionmaker() as db:
            for aoi in needed:
                results[aoi.code]["days_checked"] += 1
                lat, lon = aoi_points[aoi.id]
                try:
                    precip_mm = _extract_precip_mm(nc4_path, lat, lon)
                except Exception as exc:  # noqa: BLE001 -- isolate per-AOI extraction failures
                    results[aoi.code]["errors"].append(f"{day.date()}: {exc}")
                    continue
                db.add(
                    WeatherObservation(
                        aoi_id=aoi.id,
                        source=SOURCE,
                        observed_at=day,
                        precipitation_mm=precip_mm,
                        raw={"granule_file": nc4_path.name, "short_name": SHORT_NAME, "version": VERSION},
                    )
                )
                results[aoi.code]["new_observations"] += 1
            await db.commit()

    return results
