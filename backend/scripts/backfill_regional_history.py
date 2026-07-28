#!/usr/bin/env python
"""Extend the daily trigger history from the 104-segment corridor to the whole
regional event set, because the corridor is the test bed, not the target.

Points included (all dated): 86 real COOLR positives + 86 road-matched negatives
(calibration set), the 26 landslides2023 slides, and the 14 corridor-linked
events -- 212 points, which collapse onto 135 reanalysis cells at 0.1 deg.
Negatives are included deliberately: they are matched sites that did NOT slide,
so they price the alarm load at comparable locations instead of extrapolating it
from one corridor.

Each point keeps a `regime` tag (range/elevation/climate band) so the validation
can test whether nearby same-lithology, same-season sites really do behave alike
-- rather than assuming it -- and so the arid Balochistan outliers can be
analysed separately instead of silently averaged in.

Reuses any corridor chunk already cached. Same rate-limit discipline as
backfill_corridor_history.py (Open-Meteo weights by locations x days x vars, and
limits both per-minute (400 + reason) and per-hour (429)).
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

from geoalchemy2.shape import to_shape
from sqlalchemy import select

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.historical_events import HistoricalLandslideEvent
from app.db.session import get_sessionmaker

logger = logging.getLogger("backfill_regional_history")

OUT = Path(__file__).resolve().parent / "landslide_training" / "output"
HIST = OUT / "corridor_history"          # reuse the corridor chunk cache
RD = OUT / "regional_history"
START, END = "2006-01-01", date.today().isoformat()
GRID_DEG = 0.1
CELLS_PER_CALL = 4
# Weight-reduced variable set. Open-Meteo's quota is charged on data VOLUME
# (locations x days x variables), and 135 cells x 7512 days x 5 vars = 5.1M values
# exhausted the free tier's DAILY budget (sustained 429s that 17-minute backoffs
# could not clear). Three base variables = 3.0M values, a 40% cut, and nothing is
# actually lost:
#   tmean    -> derived as (tmin + tmax) / 2
#   snowfall -> derived as precipitation falling while tmean < ~1C
# Both are disclosed derivations, not silent substitutions; freeze-thaw needs
# tmin/tmax crossing zero, which is measured directly either way.
DAILY_VARS = "precipitation_sum,temperature_2m_min,temperature_2m_max"
ATTEMPTS = 14
INTER_CALL_SLEEP = 25.0
RATE_LIMIT_SLEEP = 65.0


def cell_of(lat: float, lon: float) -> tuple[float, float]:
    return (round(round(lat / GRID_DEG) * GRID_DEG, 4), round(round(lon / GRID_DEG) * GRID_DEG, 4))


def regime(lat: float, lon: float) -> str:
    """Coarse, disclosed banding -- NOT a fitted classification. Only used to
    stratify the validation so distinct climatic regimes are not averaged
    together (the arid south is not the Karakoram)."""
    if lat < 32.0:
        return "arid_south"          # Balochistan / Zhob / Fort Minto
    if lat >= 35.5:
        return "karakoram_north"     # Skardu / Hunza / upper Gilgit
    return "himalaya_kkh"            # corridor + immediate surrounds


async def collect_points() -> list[dict]:
    pts: list[dict] = []
    calib = json.loads((OUT / "kkh172_hma_rows_rain_on_snow.json").read_text(encoding="utf-8"))
    for r in calib:
        pts.append({"point_id": r["point_id"], "lat": r["lat"], "lon": r["lon"],
                    "date": str(r["reference_date"])[:10],
                    "source": "calib_pos" if r["label"] == 1 else "calib_neg",
                    "label": r["label"]})
    slides = json.loads((OUT / "slides2023_hma_rows_rain_on_snow.json").read_text(encoding="utf-8"))
    for r in slides:
        pts.append({"point_id": r["point_id"], "lat": r["lat"], "lon": r["lon"],
                    "date": str(r["reference_date"])[:10], "source": "slides2023", "label": 1})

    sm = get_sessionmaker()
    async with sm() as db:
        ids = (await db.execute(
            select(CorridorSegment.aoi_id).join(Corridor, Corridor.id == CorridorSegment.corridor_id)
            .where(Corridor.code == "thakot_dasu_kkh"))).scalars().all()
        evs = (await db.execute(
            select(HistoricalLandslideEvent)
            .where(HistoricalLandslideEvent.nearest_segment_aoi_id.in_(ids))
            .where(HistoricalLandslideEvent.event_date.isnot(None)))).scalars().all()
        seg_rows = (await db.execute(
            select(AOI.code, AOI.centroid.ST_Y().label("lat"), AOI.centroid.ST_X().label("lon"))
            .join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
            .join(Corridor, Corridor.id == CorridorSegment.corridor_id)
            .where(Corridor.code == "thakot_dasu_kkh"))).all()

    for e in evs:
        g = to_shape(e.geom)
        pts.append({"point_id": f"corridor_event_{e.id}", "lat": g.y, "lon": g.x,
                    "date": e.event_date.date().isoformat(), "source": "corridor_event", "label": 1})
    for s in seg_rows:
        pts.append({"point_id": s.code, "lat": float(s.lat), "lon": float(s.lon),
                    "date": None, "source": "corridor_segment", "label": None})

    for p in pts:
        c = cell_of(p["lat"], p["lon"])
        p["grid_lat"], p["grid_lon"] = c
        p["regime"] = regime(p["lat"], p["lon"])
    return pts


async def fetch_cells(cells: list[tuple[float, float]], priority: set | None = None) -> dict[tuple[float, float], dict]:
    RD.mkdir(parents=True, exist_ok=True)
    url = get_settings().open_meteo_archive_url
    series: dict[tuple[float, float], dict] = {}

    # reuse anything the corridor run already pulled
    for cache in sorted(HIST.glob("raw_chunk_*.json")):
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        for d in data:
            key = cell_of(d.get("latitude"), d.get("longitude"))
            series[key] = d
    reused = len([c for c in cells if c in series])
    logger.info("reused %d/%d cells from the corridor cache", reused, len(cells))

    todo = [c for c in cells if c not in series]
    # Quota-aware ordering: cells containing real slides go first, so a run that
    # gets cut off by the daily budget still yields recall numbers; the
    # pseudo-absence cells (which only price false alarms) can finish later.
    if priority:
        todo.sort(key=lambda c: (c not in priority, c))
        logger.info("prioritised %d positive-event cells ahead of %d others",
                    sum(1 for c in todo if c in priority), sum(1 for c in todo if c not in priority))
    chunks = [todo[i:i + CELLS_PER_CALL] for i in range(0, len(todo), CELLS_PER_CALL)]
    logger.info("%d cells to fetch in %d requests", len(todo), len(chunks))
    if not todo:
        return series

    for i, chunk in enumerate(chunks):
        cache = RD / f"raw_chunk_{i:03d}.json"
        if cache.exists():
            data = json.loads(cache.read_text(encoding="utf-8"))
        else:
            params = {"latitude": ",".join(str(la) for la, _ in chunk),
                      "longitude": ",".join(str(lo) for _, lo in chunk),
                      "start_date": START, "end_date": END,
                      "daily": DAILY_VARS, "timezone": "UTC"}
            data = None
            for attempt in range(ATTEMPTS):
                try:
                    async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=15.0)) as cl:
                        resp = await cl.get(url, params=params)
                    if resp.status_code in (400, 429):
                        reason = ""
                        try:
                            reason = resp.json().get("reason", "")
                        except Exception:  # noqa: BLE001
                            reason = resp.text[:160]
                        if resp.status_code == 429 or "limit exceeded" in reason.lower():
                            # Two 17-min backoffs in a row means the DAILY budget is
                            # gone, not the minutely one -- stop burning wall-clock
                            # and let the caller write out what it has (resumable).
                            if attempt >= 5:
                                logger.warning("chunk %d: still rate limited after %d attempts -- "
                                               "daily quota exhausted, stopping here", i, attempt + 1)
                                return series
                            wait = RATE_LIMIT_SLEEP * (2 ** min(attempt, 4))
                            logger.info("chunk %d rate limited (%s) -- waiting %.0fs", i, resp.status_code, wait)
                            await asyncio.sleep(wait)
                            continue
                        raise RuntimeError(f"archive rejected chunk {i}: {reason}")
                    resp.raise_for_status()
                    data = resp.json()
                    break
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as exc:
                    logger.warning("chunk %d attempt %d: %s", i, attempt + 1, exc)
                    await asyncio.sleep(10 * (attempt + 1))
            if data is None:
                raise RuntimeError(f"chunk {i}: exhausted {ATTEMPTS} attempts")
            data = data if isinstance(data, list) else [data]
            cache.write_text(json.dumps(data), encoding="utf-8")
            await asyncio.sleep(INTER_CALL_SLEEP)

        for c, d in zip(chunk, data):
            series[c] = d
        logger.info("progress %d/%d chunks (%d cells held)", i + 1, len(chunks), len(series))
    return series


def _roll(vals, n):
    out, acc, win = [], 0.0, []
    for v in vals:
        win.append(v)
        if len(win) > n:
            d = win.pop(0)
            if d is not None:
                acc -= d
        if v is not None:
            acc += v
        out.append(None if (len(win) < n or any(w is None for w in win)) else round(acc, 2))
    return out


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    RD.mkdir(parents=True, exist_ok=True)
    pts = await collect_points()
    (RD / "regional_points.json").write_text(json.dumps(pts, indent=2, default=str), encoding="utf-8")
    cells = sorted({(p["grid_lat"], p["grid_lon"]) for p in pts})
    logger.info("%d points -> %d unique %.2fdeg cells", len(pts), len(cells), GRID_DEG)

    pos_cells = {(p["grid_lat"], p["grid_lon"]) for p in pts if p.get("date") and p.get("label") == 1}
    series = await fetch_cells(cells, priority=pos_cells)

    out = RD / "regional_daily_history.csv.gz"
    n = 0
    with gzip.open(out, "wt", encoding="utf-8", newline="") as fh:
        fh.write("grid_lat,grid_lon,date,precip_mm,tmean_c,tmin_c,tmax_c,snowfall_cm,"
                 "rain_3d,rain_7d,rain_15d,rain_30d\n")
        written_cells = 0
        for (la, lo) in cells:
            d = series.get((la, lo))
            if d is None:
                continue  # not fetched yet (daily quota) -- a later resume fills it in
            dd = d["daily"]
            t = dd["time"]; pr = dd["precipitation_sum"]
            tn = dd["temperature_2m_min"]; tx = dd["temperature_2m_max"]
            # tmean/snowfall are derived when not fetched (see DAILY_VARS note)
            tm = dd.get("temperature_2m_mean")
            if tm is None:
                tm = [None if (a is None or b is None) else round((a + b) / 2.0, 2)
                      for a, b in zip(tn, tx)]
            sn = dd.get("snowfall_sum")
            if sn is None:
                sn = [(p if (p is not None and mt is not None and mt < 1.0) else 0.0)
                      for p, mt in zip(pr, tm)]
            written_cells += 1
            r3, r7, r15, r30 = _roll(pr, 3), _roll(pr, 7), _roll(pr, 15), _roll(pr, 30)
            for i, day in enumerate(t):
                f = lambda x: "" if x is None else x  # noqa: E731
                fh.write(f"{la},{lo},{day},{f(pr[i])},{f(tm[i])},{f(tn[i])},{f(tx[i])},{f(sn[i])},"
                         f"{f(r3[i])},{f(r7[i])},{f(r15[i])},{f(r30[i])}\n")
                n += 1
    logger.info("wrote %s (%d rows, %d/%d cells fetched)", out, n, written_cells, len(cells))
    if written_cells < len(cells):
        logger.warning("%d cells still unfetched (daily API quota) -- re-run to resume; "
                       "positive-event cells were fetched first so recall is already computable",
                       len(cells) - written_cells)


if __name__ == "__main__":
    asyncio.run(main())
