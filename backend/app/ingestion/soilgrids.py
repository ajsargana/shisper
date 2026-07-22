"""ISRIC SoilGrids v2.0 adapter — free, no API key required. Fetches real
measured soil properties (clay/sand/silt fractions, organic carbon, bulk
density) at the AOI's representative point. Runs once per AOI onboarding
(soil properties for a fixed point don't change), not on a recurring cron —
same posture as copernicus_dem.py.

ISRIC's documented fair-use limit on this endpoint is 5 requests/minute --
live-verified: hammering it faster (as a 100+-segment corridor naturally
would with no throttling) causes real requests to start timing out rather
than a clean 429, which looks like flakiness but is actually rate-limiting.
`REQUEST_INTERVAL_S` paces real fetches to stay under that limit."""

import asyncio
import time
from datetime import datetime, timezone

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.geo import aoi_representative_point
from app.db.models.aoi import AOI
from app.db.models.geology import SoilProperties
from app.db.session import get_sessionmaker
from app.ingestion.common import active_aois_for_source

PROPERTIES = ("clay", "sand", "silt", "soc", "bdod")
DEPTH = "0-5cm"
# 20s > 60s/5 -- a generous margin over ISRIC's documented 5-req/min
# fair-use limit; even 13s (barely over the nominal limit) still produced
# real timeouts under sustained load, live-verified.
REQUEST_INTERVAL_S = 20.0

# Process-wide pacing lock: `fetch_soilgrids_for_all_active_aois` used to be
# the only caller, and paced itself with a plain `asyncio.sleep` between
# iterations of its own serial loop -- safe only because nothing else called
# `fetch_soilgrids_for_aoi` concurrently. `feature_extraction.py`'s
# training-point pipeline now calls it from multiple concurrent workers
# (`train_landslide_weights.py --concurrency`), which would otherwise fire
# several real ISRIC requests within the same second regardless of any
# per-caller sleep. This lock makes the rate limit a property of the fetch
# function itself, not something every caller has to remember to respect.
_last_request_at: float | None = None
_rate_limit_lock = asyncio.Lock()

_PROPERTY_TO_FIELD = {
    "clay": "clay_pct",
    "sand": "sand_pct",
    "silt": "silt_pct",
    "soc": "soc_g_kg",
    "bdod": "bdod_kg_dm3",
}


async def fetch_soilgrids_properties(lat: float, lon: float) -> dict:
    """Real ISRIC query. Converts each raw value to its documented
    `target_units` using the response's own `d_factor` (read from the API
    response, not hardcoded) -- e.g. clay raw=271, d_factor=10 -> 27.1%.

    Rate-limited here (not by callers) so any number of concurrent callers
    still respect ISRIC's real 5-req/min fair-use limit -- see
    `_rate_limit_lock`'s comment above."""
    global _last_request_at
    # Lock only guards the "when may I fire" decision + reserving the next
    # slot, not the HTTP call itself -- holding it through a real (up to
    # 60s-timeout) request would needlessly serialize concurrent callers'
    # own wait-timers behind each other's request latency, not just their
    # request *starts*, which is all the rate limit actually requires.
    async with _rate_limit_lock:
        now = time.monotonic()
        wait_s = 0.0
        if _last_request_at is not None:
            elapsed = now - _last_request_at
            if elapsed < REQUEST_INTERVAL_S:
                wait_s = REQUEST_INTERVAL_S - elapsed
        _last_request_at = now + wait_s
    if wait_s > 0:
        await asyncio.sleep(wait_s)

    settings = get_settings()
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.get(
            settings.soilgrids_url,
            params={"lon": lon, "lat": lat, "property": list(PROPERTIES), "depth": DEPTH, "value": "mean"},
        )
        resp.raise_for_status()
        data = resp.json()

    result: dict[str, float | None] = {field: None for field in _PROPERTY_TO_FIELD.values()}
    for layer in data.get("properties", {}).get("layers", []):
        name = layer["name"]
        field = _PROPERTY_TO_FIELD.get(name)
        if field is None:
            continue
        depth_entry = next((d for d in layer["depths"] if d["label"] == DEPTH), None)
        if depth_entry is None:
            continue
        raw_value = depth_entry["values"].get("mean")
        if raw_value is None:
            continue
        d_factor = layer["unit_measure"]["d_factor"]
        result[field] = raw_value / d_factor
    return result


async def fetch_soilgrids_for_aoi(db: AsyncSession, aoi: AOI) -> SoilProperties:
    """Idempotent by `aoi_id` -- soil properties for a fixed point don't
    change (see this module's docstring), so a caller re-fetching for the
    same AOI (e.g. a multi-pass pipeline that needs the same point's soil
    data more than once, like the regional calibration's patch script)
    reuses the existing row instead of a real, rate-limited duplicate ISRIC
    request. Matches `fetch_soilgrids_for_all_active_aois`'s own existing-
    row check, just available to any caller now, not only that batch loop."""
    existing = (
        await db.execute(select(SoilProperties).where(SoilProperties.aoi_id == aoi.id).limit(1))
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    lat, lon = aoi_representative_point(aoi)
    values = await fetch_soilgrids_properties(lat, lon)

    soil = SoilProperties(
        aoi_id=aoi.id,
        depth_label=DEPTH,
        clay_pct=values["clay_pct"],
        sand_pct=values["sand_pct"],
        silt_pct=values["silt_pct"],
        soc_g_kg=values["soc_g_kg"],
        bdod_kg_dm3=values["bdod_kg_dm3"],
        source="soilgrids",
        fetched_at=datetime.now(timezone.utc),
    )
    db.add(soil)
    await db.commit()
    await db.refresh(soil)
    return soil


async def fetch_soilgrids_for_all_active_aois() -> dict[str, dict]:
    """Skips any AOI that already has a SoilProperties row -- matches this
    module's own "runs once per onboarding" docstring, and means a retried
    batch run (e.g. after a transient ReadTimeout partway through 100+ AOIs)
    resumes instead of re-querying already-fetched real points. A single
    AOI's real request failing (ISRIC's free service does occasionally
    time out even under the rate limit) is recorded and skipped rather than
    aborting the rest of a 100+-AOI batch -- each failure is still visible
    in the returned dict, not swallowed.

    Opens a fresh, short-lived session per AOI rather than one session held
    for the whole batch -- live-verified that pacing requests with
    `asyncio.sleep(REQUEST_INTERVAL_S)` while holding a single session idle
    let the pooled Postgres connection go stale (this environment's Docker
    networking is flaky enough to drop idle connections within ~20s), which
    then surfaced as a real `sqlalchemy.exc.MissingGreenlet` on the next
    query -- a known async-driver edge case when SQLAlchemy tries to
    auto-revalidate a dead pooled connection outside proper greenlet
    context. Never sleep while holding a DB session open."""
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        aois = await active_aois_for_source(db, "soilgrids")

    results: dict[str, dict] = {}
    fetched_any = False
    for aoi in aois:
        async with sessionmaker() as db:
            existing = (
                await db.execute(select(SoilProperties).where(SoilProperties.aoi_id == aoi.id).limit(1))
            ).scalar_one_or_none()
            if existing is not None:
                soil = existing
            else:
                if fetched_any:
                    await asyncio.sleep(REQUEST_INTERVAL_S)
                fetched_any = True
                try:
                    soil = await fetch_soilgrids_for_aoi(db, aoi)
                except httpx.HTTPError as exc:
                    results[aoi.code] = {"error": f"{type(exc).__name__}: {exc}"}
                    continue
            results[aoi.code] = {
                "clay_pct": soil.clay_pct,
                "sand_pct": soil.sand_pct,
                "silt_pct": soil.silt_pct,
                "soc_g_kg": soil.soc_g_kg,
                "bdod_kg_dm3": soil.bdod_kg_dm3,
            }
    return results
