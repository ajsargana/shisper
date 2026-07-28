#!/usr/bin/env python
"""Extract real per-point HMA-8m factor rows for the landslides2023 shapefile
points, so all three models (L2 deployed weighted-engine, GB, RF) can be scored
on genuine site-specific inputs -- not terrain borrowed from a distant corridor
segment (the deficiency of the older score_slides_2023.py).

Reuses the calibration's own extract_features_for_point with dem_source=hma_8m:
real NASA HMA 8m terrain at each slide (GLO-30 fallback off HMA coverage / all-
void), all dynamic factors (rainfall/seismic/soil-moisture/thaw/NDVI-BSI)
reconstructed at the slide's own lat/lon and real date, and fault/river/density
from the regionally-ingested DB layers. Per-point UTM so terrain is measured in
the right projection even for the far Balochistan points.

Resumable: each extracted row is appended to slides2023_hma_rows.jsonl; a re-run
skips points already present. Points with no parseable date are skipped (the
dynamic factors need one), matching the calibration/backtest convention.
"""

import asyncio
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.session import get_sessionmaker
from scripts.landslide_training.aoi_provisioning import create_training_aoi
from scripts.landslide_training.feature_extraction import (
    _faults_roads_and_rivers_in_bbox,
    extract_features_for_point,
)
from scripts.landslide_training.sampling import SamplePoint, fetch_positive_samples

logger = logging.getLogger("extract_slides2023_hma")

HERE = Path(__file__).resolve().parent
SLIDES = HERE / "slides.json"
ROWS = HERE / "landslide_training" / "output" / "slides2023_hma_rows.jsonl"
RUN_ID = "slides2023"
LOCAL_BBOX_DEG = 0.5  # +-0.5deg (~55km) local window for fault/river/density geoms
CONCURRENCY = 3  # concurrent points, each its own DB session -- moderate to avoid hammering CDS/ERA5


def _utm_epsg(lat: float, lon: float) -> str:
    zone = int((lon + 180) / 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def _done_ids() -> set[str]:
    if not ROWS.exists():
        return set()
    return {json.loads(l)["point_id"] for l in ROWS.read_text(encoding="utf-8").splitlines() if l.strip()}


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    slides = json.load(open(SLIDES, encoding="utf-8"))
    ROWS.parent.mkdir(parents=True, exist_ok=True)
    done = _done_ids()
    sm = get_sessionmaker()

    # Deployed thresholds/weights live on the corridor segment AOIs; grab one to
    # confirm config is present (scoring uses it later). Also gives us the
    # regional inventory bbox anchor.
    async with sm() as db:
        seg = (
            await db.execute(
                select(AOI).join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
                .join(Corridor, Corridor.id == CorridorSegment.corridor_id)
                .where(Corridor.code == "thakot_dasu_kkh").limit(1)
            )
        ).scalar_one()
        assert "landslide_hazard_weights" in seg.config_snapshot, "corridor AOI missing landslide config"

    dated = [(s, l, la, lo, d) for (s, l, la, lo, d, _r) in slides if d and not (la == 0 and lo == 0)]
    lons = [lo for _s, _l, _la, lo, _d in dated]
    lats = [la for _s, _l, la, _lo, _d in dated]
    inv_bbox = (min(lons) - 1, min(lats) - 1, max(lons) + 1, max(lats) + 1)
    logger.info("fetching regional COOLR density inventory over %s ...", inv_bbox)
    density_inventory = await fetch_positive_samples(inv_bbox)
    logger.info("%d COOLR prior events in inventory", len(density_inventory))

    todo = [(s, l, la, lo, d) for (s, l, la, lo, d) in dated if f"slide_{s}" not in done]
    logger.info("%d dated points; %d already extracted; %d to do (%d concurrent workers)",
                len(dated), len(done), len(todo), CONCURRENCY)

    sem = asyncio.Semaphore(CONCURRENCY)
    write_lock = asyncio.Lock()
    progress = [0]

    async def _one(sno, loc, lat, lon, date_iso) -> None:
        pid = f"slide_{sno}"
        ed = datetime.fromisoformat(date_iso).replace(tzinfo=timezone.utc)
        point = SamplePoint(point_id=pid, lat=lat, lon=lon, label=1, reference_date=ed, source="slides2023")
        local_bbox = (lon - LOCAL_BBOX_DEG, lat - LOCAL_BBOX_DEG, lon + LOCAL_BBOX_DEG, lat + LOCAL_BBOX_DEG)
        async with sem:
            try:
                async with sm() as db:
                    aoi = await create_training_aoi(db, RUN_ID, 1, sno, lat, lon, _utm_epsg(lat, lon))
                    faults, roads, rivers = await _faults_roads_and_rivers_in_bbox(db, local_bbox)
                    row = await extract_features_for_point(
                        db, aoi, point, density_inventory, faults, roads, rivers, dem_source="hma_8m"
                    )
                row["sno"] = sno
                row["location"] = loc
                async with write_lock:
                    with ROWS.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, default=str) + "\n")
                    progress[0] += 1
                logger.info("[%d/%d] #%s %s: slope=%.1f rain7d=%s toe=%s", progress[0], len(todo), sno, loc,
                            row.get("slope") or -1, row.get("rainfall_7d"), row.get("toe_erosion_proxy"))
            except Exception as exc:  # noqa: BLE001
                logger.warning("#%s %s FAILED: %s", sno, loc, exc, exc_info=True)

    await asyncio.gather(*(_one(*t) for t in todo))
    logger.info("extraction done: %d rows in %s", len(_done_ids()), ROWS)


if __name__ == "__main__":
    asyncio.run(main())
