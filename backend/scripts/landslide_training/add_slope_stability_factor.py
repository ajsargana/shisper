#!/usr/bin/env python
"""Adds `slope_stability_factor` to an existing patched rows file without
re-running thaw-depth/InSAR extraction -- those are already correct in the
source file and re-deriving them would just re-spend real ERA5/HyP3-product
work for no reason.

Reuses the source run's own already-provisioned AOI rows (matched to each
row by centroid, same approach as `build_provenance_manifest.py`) rather
than creating fresh ones under a new run_id: `fetch_soilgrids_for_aoi` is
idempotent by `aoi_id`, so a fresh AOI would force a real, rate-limited
SoilGrids re-fetch for all 157 points (~50 minutes) even though the same
real texture data already sits in the DB under the source run's AOIs (144/157
confirmed live for kkh172patch2). Reusing those AOIs makes this a cache hit
for most points and a real fetch only for the few that are missing.

Run via `docker compose exec -T backend python
scripts/landslide_training/add_slope_stability_factor.py --rows-path ...`"""

import argparse
import asyncio
import json
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from geoalchemy2.shape import to_shape
from sqlalchemy import select

from app.db.models.aoi import AOI
from app.db.session import get_sessionmaker
from app.plugins.landslide_hazard_engine.backtest import _historical_slope_stability_factor

logger = logging.getLogger("add_slope_stability_factor")

DEFAULT_OUTPUT_DIR = Path(__file__).parent / "output"
COORD_MATCH_TOLERANCE_DEG = 1e-6  # exact match: AOI centroids are written directly from each row's own (lat, lon)


def _infer_source_run_id(rows_path: Path) -> str:
    m = re.match(r"^(.+?)_rows$", rows_path.stem)
    return m.group(1) if m else rows_path.stem


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows-path", type=Path, required=True)
    p.add_argument("--source-run-id", default=None, help="defaults to inferring from --rows-path's filename")
    p.add_argument("--output-path", type=Path, default=None, help="defaults to <rows-path> with _slope_stability inserted before .json")
    args = p.parse_args()

    source_run_id = args.source_run_id or _infer_source_run_id(args.rows_path)
    output_path = args.output_path or args.rows_path.with_name(f"{args.rows_path.stem}_slope_stability.json")

    rows = json.loads(args.rows_path.read_text(encoding="utf-8"))
    sessionmaker = get_sessionmaker()

    async with sessionmaker() as db:
        aoi_rows = (
            await db.execute(select(AOI.id, AOI.centroid).where(AOI.code.like(f"training_{source_run_id}_%")))
        ).all()
    aoi_by_latlon: dict[tuple[float, float], object] = {}
    for aoi_id, centroid_wkb in aoi_rows:
        if centroid_wkb is None:
            continue
        pt = to_shape(centroid_wkb)
        aoi_by_latlon[(round(pt.y, 8), round(pt.x, 8))] = aoi_id
    logger.info("%d AOI(s) found for source run '%s'", len(aoi_by_latlon), source_run_id)

    n_computed, n_missing_aoi, n_no_slope_or_depth = 0, 0, 0
    for i, row in enumerate(rows):
        key = (round(row["lat"], 8), round(row["lon"], 8))
        aoi_id = aoi_by_latlon.get(key)
        if aoi_id is None:
            row["slope_stability_factor"] = None
            row["_slope_stability_source"] = "no_matching_source_aoi"
            n_missing_aoi += 1
            logger.warning("no matching AOI for %s (%d/%d) -- leaving slope_stability_factor null", row["point_id"], i + 1, len(rows))
            continue

        async with sessionmaker() as db:
            aoi = await db.get(AOI, aoi_id)
            fs, source = await _historical_slope_stability_factor(
                db, aoi, row.get("slope"), row.get("freeze_thaw_frequency"), row.get("soil_moisture"),
            )
        row["slope_stability_factor"] = fs
        row["_slope_stability_source"] = source
        if fs is None:
            n_no_slope_or_depth += 1
        else:
            n_computed += 1
        logger.info("%d/%d: %s slope_stability_factor=%s (%s)", i + 1, len(rows), row["point_id"], fs, source)

    output_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    logger.info(
        "wrote %s -- %d computed, %d missing source AOI, %d missing slope/depth",
        output_path, n_computed, n_missing_aoi, n_no_slope_or_depth,
    )


if __name__ == "__main__":
    asyncio.run(main())
