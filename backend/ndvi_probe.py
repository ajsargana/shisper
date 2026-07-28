"""Why is vegetation_loss/bare_soil_index ~0% available?

The code already looks back 240 days and diffs the two most recent scenes -- the
'use the last present observation' behaviour we want. So it is failing in
practice, not by design. Candidate causes, tested here:
  1. Sentinel-2 simply does not exist before ~2015 (many events are older).
  2. The STAC search finds nothing at 40% max cloud in high mountains.
  3. The 90s hard timeout kills the raster reads.
"""
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, "/srv/app")

from app.config import get_settings
from app.ingestion.sentinel_stac import search_scenes
from app.plugins.landslide_hazard_engine.backtest import _point_bbox

STAC = get_settings().sentinel_stac_url

# real slides2023 sites, spread across dates incl. pre-Sentinel-2
CASES = [
    ("shangla 2023", 34.85, 72.75, "2023-04-19"),
    ("dasu 2023", 35.30, 73.20, "2023-07-05"),
    ("kohistan 2023", 35.10, 73.05, "2023-04-18"),
    ("skardu 2023", 35.69, 74.60, "2023-07-24"),
    ("batagram 2018", 34.68, 72.98, "2018-08-26"),
    ("roundu 2003", 35.55, 74.85, "2003-05-23"),
]

for label, lat, lon, d in CASES:
    ed = datetime.fromisoformat(d).replace(tzinfo=timezone.utc)
    bbox = _point_bbox(lat, lon)
    for cloud in (40, 80):
        for lookback in (240, 730):
            start = (ed - timedelta(days=lookback)).date().isoformat()
            end = (ed + timedelta(days=5)).date().isoformat()
            try:
                items = search_scenes(STAC, bbox, ["sentinel-2-l2a"], cloud,
                                      max_items_per_collection=2, datetime_range=f"{start}/{end}")
                n = len(items)
                dates = [str(getattr(i, "datetime", "?"))[:10] for i in items]
            except Exception as e:
                n, dates = -1, [f"EXC {type(e).__name__}: {str(e)[:60]}"]
            print(f"{label:<16} cloud<{cloud:<3} lookback{lookback:>4}d -> {n} scenes {dates}")
    print()
