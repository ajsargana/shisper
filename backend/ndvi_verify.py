"""Verify the timeout fix recovers vegetation_loss/bare_soil_index through the
REAL async entrypoint, and under the concurrency that training runs use."""
import asyncio
import logging
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, "/srv/app")

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

from app.plugins.landslide_hazard_engine import backtest as B


class FakeAOI:
    config_snapshot = {"data_sources": {"sentinel_stac": {"max_cloud_cover_pct": 40}}}


CASES = [
    ("shangla 2023", 34.85, 72.75, "2023-04-19"),
    ("dasu 2023", 35.30, 73.20, "2023-07-05"),
    ("kohistan 2023", 35.10, 73.05, "2023-04-18"),
]


async def one(label, lat, lon, d):
    ed = datetime.fromisoformat(d).replace(tzinfo=timezone.utc)
    t = time.time()
    r = await B._historical_ndvi_bsi_factors(FakeAOI(), lat, lon, ed)
    ok = r["vegetation_loss"] is not None and r["bare_soil_index"] is not None
    print(f"{'PASS' if ok else 'FAIL'} {label:<16} veg_loss={r['vegetation_loss']} "
          f"bsi={r['bare_soil_index']}  ({time.time()-t:.0f}s)")
    return ok


async def main():
    print(f"NDVI_BSI_CALL_TIMEOUT_S = {B.NDVI_BSI_CALL_TIMEOUT_S}\n")
    print("--- concurrent (3 at once, as training runs do) ---")
    t = time.time()
    res = await asyncio.gather(*(one(*c) for c in CASES))
    print(f"\n{sum(res)}/{len(res)} recovered in {time.time()-t:.0f}s wall")


if __name__ == "__main__":
    asyncio.run(main())
