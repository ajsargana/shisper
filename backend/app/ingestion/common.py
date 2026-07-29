import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.geo import aoi_representative_point
from app.db.models.aoi import AOI

logger = logging.getLogger(__name__)


async def active_aois_for_source(db: AsyncSession, source_key: str) -> list[AOI]:
    """Returns active AOIs whose config has `data_sources.{source_key}.enabled: true`.
    Filtering happens in Python (not a jsonb query) since the AOI table is small —
    at most a handful of lakes even at scale."""
    result = await db.execute(select(AOI).where(AOI.active.is_(True)))
    aois = result.scalars().all()
    return [
        aoi for aoi in aois
        if aoi.config_snapshot.get("data_sources", {}).get(source_key, {}).get("enabled", False)
    ]


def group_aois_by_gridpoint(aois: list[AOI], precision: int = 1) -> dict[tuple[float, float], list[AOI]]:
    """Groups AOIs by their representative point rounded to `precision` decimals,
    so a per-point external source can be fetched ONCE per distinct grid cell and
    the result fanned out to every AOI that shares it.

    A 150km corridor of 100+ segments collapses to ~11 cells at 0.1° (~11km, the
    Open-Meteo/GPM native grid) -- turning 100+ redundant identical calls into a
    handful. Callers that must not lose sub-grid resolution (e.g. 250m SoilGrids)
    pass a higher `precision`."""
    groups: dict[tuple[float, float], list[AOI]] = {}
    for aoi in aois:
        lat, lon = aoi_representative_point(aoi)
        key = (round(lat, precision), round(lon, precision))
        groups.setdefault(key, []).append(aoi)
    return groups


def raise_if_all_failed(source_key: str, results: dict[str, dict]) -> None:
    """Raises if every AOI in a per-AOI ingest batch came back {"error": ...}.

    Per-AOI isolation (see run_for_active_aois) is correct for a single bad
    segment, but when the whole batch fails -- e.g. the upstream API is down
    -- returning a dict full of "error" entries still reads as a normal
    return to arq's cron runner: no exception means no retry, no failure
    count, and the poll silently sits on stale data until the next scheduled
    tick. Raising here lets arq's normal retry/backoff handle real outages."""
    errors = {code: r["error"] for code, r in results.items() if isinstance(r, dict) and "error" in r}
    if results and errors and len(errors) == len(results):
        raise RuntimeError(
            f"{source_key} ingest failed for all {len(errors)} AOI(s): {next(iter(errors.values()))}"
        )


async def run_for_active_aois(db: AsyncSession, source_key: str, per_aoi) -> dict[str, dict]:
    """Runs `await per_aoi(db, aoi)` for every active AOI of `source_key`,
    isolating per-AOI failures so a single transient error (a network blip on
    one segment) can't abort the whole batch and leave every AOI after it
    permanently stale. Each per_aoi is expected to commit its own rows, so work
    completed before a failure persists; on failure the session is rolled back
    and the error recorded in the result. Raises if EVERY AOI failed -- see
    raise_if_all_failed."""
    results: dict[str, dict] = {}
    for aoi in await active_aois_for_source(db, source_key):
        try:
            results[aoi.code] = await per_aoi(db, aoi)
        except Exception as exc:  # noqa: BLE001 -- isolate per-AOI failures
            logger.warning("%s ingest failed for %s (%s)", source_key, aoi.code, exc)
            await db.rollback()
            results[aoi.code] = {"error": f"{type(exc).__name__}: {exc}"}
    raise_if_all_failed(source_key, results)
    return results
