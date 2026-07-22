#!/usr/bin/env python
"""Backfills `soil_moisture` for points that don't already have a real
value -- using the new real ERA5 reanalysis fallback
(`thaw_depth.historical_era5_soil_moisture`) added alongside real SMAP in
`backtest._historical_soil_moisture`. Never overwrites an existing real
SMAP value (SMAP is the finer, direct-retrieval source; ERA5 only fills
the real gap SMAP's 2015-01-31 launch date and orbital-revisit misses
leave).

Run via `docker compose exec -T backend python
scripts/landslide_training/add_era5_soil_moisture_fallback.py --rows-path ...`"""

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.plugins.landslide_hazard_engine.backtest import _historical_soil_moisture


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows-path", type=Path, required=True)
    p.add_argument("--output-path", type=Path, default=None, help="defaults to <rows-path> with _soilmoisture inserted before .json")
    args = p.parse_args()
    output_path = args.output_path or args.rows_path.with_name(f"{args.rows_path.stem}_soilmoisture.json")

    rows = json.loads(args.rows_path.read_text(encoding="utf-8"))

    n_already, n_filled_smap, n_filled_era5, n_still_missing = 0, 0, 0, 0
    for i, row in enumerate(rows):
        if row.get("soil_moisture") is not None:
            n_already += 1
            row["_soil_moisture_source"] = row.get("_soil_moisture_source", "real_smap_9km_prior_run")
            continue
        event_date = datetime.fromisoformat(row["reference_date"])
        value, source = await _historical_soil_moisture(row["lat"], row["lon"], event_date)
        row["soil_moisture"] = value
        row["_soil_moisture_source"] = source
        if value is None:
            n_still_missing += 1
        elif source == "real_smap_9km":
            n_filled_smap += 1
        else:
            n_filled_era5 += 1
        print(f"{i + 1}/{len(rows)}: {row['point_id']} soil_moisture={value} ({source})", flush=True)

    output_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {output_path}")
    print(f"  {n_already} already had real soil_moisture (unchanged)")
    print(f"  {n_filled_smap} newly filled from real SMAP")
    print(f"  {n_filled_era5} newly filled from real ERA5 reanalysis fallback")
    print(f"  {n_still_missing} still missing (both real sources failed)")
    n_total_real = n_already + n_filled_smap + n_filled_era5
    print(f"  total real availability: {n_total_real}/{len(rows)} ({100 * n_total_real / len(rows):.1f}%)")


if __name__ == "__main__":
    asyncio.run(main())
