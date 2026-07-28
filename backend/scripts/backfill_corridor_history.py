#!/usr/bin/env python
"""Backfill the corridor's daily trigger history, so the two-layer warning
system's *trigger* thresholds can be calibrated against each segment's own
climatology instead of an absolute number that ignores it.

Why this shape:
  * 18 days of stored assessments is far too short to define "unusual for this
    segment". This pulls ~20 years of daily weather per segment.
  * It fetches TIME SERIES, not per-day scores: Open-Meteo's Archive API returns
    a whole date range in one request, and its multi-location form covers many
    segments per request. 104 segments x 20 years costs a handful of calls
    instead of ~750k. Everything else (rolling sums, per-segment monthly
    climatology, percentiles) is computed locally.
  * Static/susceptibility factors are deliberately NOT re-fetched -- they don't
    vary in time, so they cannot inform *when* a slide happens. They stay in the
    susceptibility layer, read from the DB when the two layers are combined.

Writes a tidy gzipped CSV (one row per segment-day) plus a per-segment
climatology JSON. Both are calibration inputs -- this never touches
`risk_assessments`, so the operational table keeps only real assessments.

Resumable: each location-chunk's raw response is cached under
output/corridor_history/raw_chunk_<n>.json and skipped on re-run.
"""

import asyncio
import gzip
import json
import logging
import sys
from datetime import date
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.session import get_sessionmaker

logger = logging.getLogger("backfill_corridor_history")

OUT = Path(__file__).resolve().parent / "landslide_training" / "output" / "corridor_history"
CORRIDOR = "thakot_dasu_kkh"
START = "2006-01-01"
END = date.today().isoformat()
# Open-Meteo weights each request by locations x days x variables, so a 20-year
# multi-location pull trips the minutely budget first (400 "Minutely API request
# limit exceeded") and then the hourly one (429). Two fixes, in order of
# importance:
#
# 1. GRID DEDUPLICATION. The archive is ERA5/ERA5-Land reanalysis at ~0.1 deg
#    (~11km). This corridor's 104 segments span only 0.47 x 0.37 deg, so they
#    fall into just 11 distinct grid cells -- fetching per-segment requested the
#    SAME series ~9.5x over. One request per unique cell is not an approximation;
#    it is the actual resolution of the source.
#
#    Consequence to be explicit about downstream: there are 11 distinct rainfall
#    histories here, not 104. Trigger climatology is therefore per-grid-cell,
#    while susceptibility stays genuinely per-segment. Claiming 104 independent
#    rainfall baselines would be false precision.
#
# 2. Real rate-limit backoff on BOTH the 400-with-reason and 429 forms.
GRID_DEG = 0.1
LOCATIONS_PER_CALL = 4
DAILY_VARS = "precipitation_sum,temperature_2m_mean,temperature_2m_min,temperature_2m_max,snowfall_sum"
ATTEMPTS = 12
INTER_CALL_SLEEP = 20.0
RATE_LIMIT_SLEEP = 65.0


async def _segments() -> list[dict]:
    sm = get_sessionmaker()
    async with sm() as db:
        rows = (
            await db.execute(
                select(AOI.id, AOI.code,
                       AOI.centroid.ST_Y().label("lat"), AOI.centroid.ST_X().label("lon"))
                .join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
                .join(Corridor, Corridor.id == CorridorSegment.corridor_id)
                .where(Corridor.code == CORRIDOR)
                .order_by(AOI.code)
            )
        ).all()
    return [{"aoi_id": str(r.id), "code": r.code, "lat": float(r.lat), "lon": float(r.lon)} for r in rows]


async def _fetch_chunk(chunk: list[dict], idx: int) -> list[dict]:
    cache = OUT / f"raw_chunk_{idx:03d}.json"
    if cache.exists():
        logger.info("chunk %d: cached", idx)
        return json.loads(cache.read_text(encoding="utf-8"))

    params = {
        "latitude": ",".join(str(s["lat"]) for s in chunk),
        "longitude": ",".join(str(s["lon"]) for s in chunk),
        "start_date": START,
        "end_date": END,
        "daily": DAILY_VARS,
        "timezone": "UTC",
    }
    url = get_settings().open_meteo_archive_url
    last: Exception | None = None
    for attempt in range(ATTEMPTS):
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=15.0)) as client:
                resp = await client.get(url, params=params)
                # Rate limiting arrives BOTH as 400-with-a-JSON-reason (minutely)
                # and as bare 429 (hourly/daily). Treat both as "wait", never as
                # a fast retry -- a short backoff just burns more quota.
                if resp.status_code in (400, 429):
                    reason = ""
                    try:
                        reason = resp.json().get("reason", "")
                    except Exception:  # noqa: BLE001
                        reason = resp.text[:200]
                    if resp.status_code == 429 or "limit exceeded" in reason.lower():
                        wait = RATE_LIMIT_SLEEP * (2 ** min(attempt, 4))
                        logger.info("chunk %d: rate limited (%s), waiting %.0fs",
                                    idx, resp.status_code, wait)
                        await asyncio.sleep(wait)
                        continue
                    raise RuntimeError(f"archive rejected chunk {idx}: {reason}")
                resp.raise_for_status()
                data = resp.json()
            break
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.HTTPStatusError) as exc:
            last = exc
            logger.warning("chunk %d attempt %d failed: %s", idx, attempt + 1, exc)
            await asyncio.sleep(5 * (attempt + 1))
    else:
        raise last or RuntimeError(f"chunk {idx}: exhausted {ATTEMPTS} attempts (rate limited)")

    out = data if isinstance(data, list) else [data]
    if len(out) != len(chunk):
        raise RuntimeError(f"chunk {idx}: got {len(out)} series for {len(chunk)} segments")
    cache.write_text(json.dumps(out), encoding="utf-8")
    logger.info("chunk %d: fetched %d series (%d days each)", idx, len(out), len(out[0]["daily"]["time"]))
    return out


def _roll(vals: list[float | None], n: int) -> list[float | None]:
    """Trailing n-day sum ending at each index (inclusive). None if any gap."""
    out: list[float | None] = []
    acc = 0.0
    window: list[float | None] = []
    for v in vals:
        window.append(v)
        if len(window) > n:
            dropped = window.pop(0)
            if dropped is not None:
                acc -= dropped
        if v is not None:
            acc += v
        out.append(None if (len(window) < n or any(w is None for w in window)) else round(acc, 2))
    return out


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    segs = await _segments()
    logger.info("corridor %s: %d segments, window %s..%s", CORRIDOR, len(segs), START, END)

    # --- collapse segments onto the reanalysis grid (see GRID_DEG note above) ---
    def cell_of(s: dict) -> tuple[float, float]:
        return (round(round(s["lat"] / GRID_DEG) * GRID_DEG, 4),
                round(round(s["lon"] / GRID_DEG) * GRID_DEG, 4))

    cells: dict[tuple[float, float], list[dict]] = {}
    for s in segs:
        cells.setdefault(cell_of(s), []).append(s)
    cell_keys = sorted(cells)
    logger.info("%d segments collapse to %d unique %.2fdeg grid cells -- %.1fx fewer requests",
                len(segs), len(cell_keys), GRID_DEG, len(segs) / len(cell_keys))

    cell_points = [{"lat": la, "lon": lo, "code": f"cell_{la}_{lo}"} for la, lo in cell_keys]
    chunks = [cell_points[i:i + LOCATIONS_PER_CALL] for i in range(0, len(cell_points), LOCATIONS_PER_CALL)]
    cell_series: dict[tuple[float, float], dict] = {}
    for i, chunk in enumerate(chunks):
        cached = (OUT / f"raw_chunk_{i:03d}.json").exists()
        data = await _fetch_chunk(chunk, i)
        for cp, d in zip(chunk, data):
            cell_series[(cp["lat"], cp["lon"])] = d
        logger.info("progress: %d/%d chunks (%d/%d cells)", i + 1, len(chunks),
                    len(cell_series), len(cell_keys))
        if not cached and i + 1 < len(chunks):
            await asyncio.sleep(INTER_CALL_SLEEP)

    # fan each cell's series back out to every segment sharing that cell
    series: list[tuple[dict, dict]] = []
    for key in cell_keys:
        for s in cells[key]:
            s = {**s, "grid_lat": key[0], "grid_lon": key[1],
                 "segments_sharing_cell": len(cells[key])}
            series.append((s, cell_series[key]))

    csv_path = OUT / "corridor_daily_trigger_history.csv.gz"
    clim_path = OUT / "corridor_segment_climatology.json"
    climatology: dict[str, dict] = {}
    n_rows = 0

    with gzip.open(csv_path, "wt", encoding="utf-8", newline="") as fh:
        fh.write("segment_code,date,precip_mm,tmean_c,tmin_c,tmax_c,snowfall_cm,"
                 "rain_3d,rain_7d,rain_15d,rain_30d,rain7d_pct_of_own_history,month_anomaly_pct\n")
        for seg, data in series:
            d = data["daily"]
            times = d["time"]
            precip = d["precipitation_sum"]
            tmean = d["temperature_2m_mean"]
            tmin = d["temperature_2m_min"]
            tmax = d["temperature_2m_max"]
            snow = d.get("snowfall_sum") or [None] * len(times)

            r3, r7, r15, r30 = _roll(precip, 3), _roll(precip, 7), _roll(precip, 15), _roll(precip, 30)

            # per-segment monthly climatology of the 7-day antecedent total --
            # the baseline "normal for this segment, this time of year"
            by_month: dict[int, list[float]] = {m: [] for m in range(1, 13)}
            for t, v in zip(times, r7):
                if v is not None:
                    by_month[int(t[5:7])].append(v)
            month_mean = {m: (sum(v) / len(v) if v else None) for m, v in by_month.items()}
            valid7 = sorted(v for v in r7 if v is not None)
            climatology[seg["code"]] = {
                "aoi_id": seg["aoi_id"], "lat": seg["lat"], "lon": seg["lon"],
                # which reanalysis cell this segment's weather actually came from,
                # and how many segments share it -- so downstream code cannot
                # mistake these for 104 independent rainfall histories
                "grid_lat": seg.get("grid_lat"), "grid_lon": seg.get("grid_lon"),
                "segments_sharing_cell": seg.get("segments_sharing_cell"),
                "n_days": len(times),
                "rain7d_mean": round(sum(valid7) / len(valid7), 2) if valid7 else None,
                "rain7d_p50": valid7[len(valid7) // 2] if valid7 else None,
                "rain7d_p90": valid7[int(len(valid7) * 0.90)] if valid7 else None,
                "rain7d_p95": valid7[int(len(valid7) * 0.95)] if valid7 else None,
                "rain7d_p99": valid7[int(len(valid7) * 0.99)] if valid7 else None,
                "rain7d_max": valid7[-1] if valid7 else None,
                "monthly_rain7d_mean": {str(m): (round(v, 2) if v is not None else None)
                                        for m, v in month_mean.items()},
            }

            for i, t in enumerate(times):
                v7 = r7[i]
                pct = None
                if v7 is not None and valid7:
                    lo, hi = 0, len(valid7)
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if valid7[mid] < v7:
                            lo = mid + 1
                        else:
                            hi = mid
                    pct = round(100.0 * lo / len(valid7), 2)
                mm = month_mean[int(t[5:7])]
                anom = None
                if v7 is not None and mm not in (None, 0):
                    anom = round(100.0 * (v7 - mm) / mm, 1)

                def f(x):
                    return "" if x is None else x

                fh.write(f"{seg['code']},{t},{f(precip[i])},{f(tmean[i])},{f(tmin[i])},{f(tmax[i])},"
                         f"{f(snow[i])},{f(r3[i])},{f(v7)},{f(r15[i])},{f(r30[i])},{f(pct)},{f(anom)}\n")
                n_rows += 1
            logger.info("%s: %d days", seg["code"], len(times))

    clim_path.write_text(json.dumps(climatology, indent=2), encoding="utf-8")
    logger.info("wrote %s (%d rows) and %s", csv_path, n_rows, clim_path)


if __name__ == "__main__":
    asyncio.run(main())
