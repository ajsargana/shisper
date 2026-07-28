"""The STAC search succeeds, so the None must come from the raster read or the
hard timeout. Times each stage of the real code path."""
import sys
import time
from datetime import datetime, timedelta, timezone

sys.path.insert(0, "/srv/app")

from app.config import get_settings
from app.plugins.landslide_hazard_engine import backtest as B

STAC = get_settings().sentinel_stac_url
CASES = [
    ("shangla 2023", 34.85, 72.75, "2023-04-19"),
    ("dasu 2023", 35.30, 73.20, "2023-07-05"),
]

for label, lat, lon, d in CASES:
    ed = datetime.fromisoformat(d).replace(tzinfo=timezone.utc)
    bbox = B._point_bbox(lat, lon)
    start = (ed - timedelta(days=B.NDVI_BSI_LOOKBACK_DAYS)).date().isoformat()
    end = (ed + timedelta(days=B.NDVI_BSI_FORWARD_DAYS)).date().isoformat()

    print(f"\n--- {label} bbox={tuple(round(x,4) for x in bbox)} ---")
    t0 = time.time()
    items = B.search_scenes(STAC, bbox, ["sentinel-2-l2a"], 40, max_items_per_collection=2,
                            datetime_range=f"{start}/{end}")
    print(f"  search: {len(items)} items in {time.time()-t0:.1f}s")

    for i, it in enumerate(items):
        t1 = time.time()
        try:
            ndvi, bsi = B._mean_ndvi_bsi_for_item(it, bbox)
            print(f"  item[{i}] {str(getattr(it,'datetime','?'))[:10]}: ndvi={ndvi} bsi={bsi}  ({time.time()-t1:.1f}s)")
        except Exception as e:
            print(f"  item[{i}] RAISED {type(e).__name__}: {str(e)[:150]}  ({time.time()-t1:.1f}s)")

    t2 = time.time()
    direct = B._fetch_ndvi_bsi_for_point(STAC, bbox, 40, start, end)
    print(f"  _fetch_ndvi_bsi_for_point -> {direct}  ({time.time()-t2:.1f}s)")

    t3 = time.time()
    viahard = B._run_with_hard_timeout(B._fetch_ndvi_bsi_for_point,
                                       (STAC, bbox, 40, start, end), B.HISTORICAL_CALL_TIMEOUT_S)
    print(f"  via _run_with_hard_timeout({B.HISTORICAL_CALL_TIMEOUT_S}s) -> {viahard}  ({time.time()-t3:.1f}s)")
