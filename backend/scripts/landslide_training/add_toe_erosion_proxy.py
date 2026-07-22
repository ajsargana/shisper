#!/usr/bin/env python
"""Adds real `toe_erosion_proxy` to an existing patched rows file --
0% available in every prior extraction (`kkh172v1` and everything patched
from it) not because of any satellite-era constraint (unlike soil_moisture/
vegetation_loss/bare_soil_index), but a stale-snapshot bug: the training
set was extracted 2026-07-16, before real river data existed for this wide
75km-buffered training bbox at all -- `RiverFeature` rows only got fetched
2026-07-18 (a side effect of this session's own dry-run testing of
`train_landslide_weights.py`). `feature_extraction.py` already computes
this correctly (corridor-agnostic nearest-river distance, see its module
docstring) for any *future* full extraction; this script backfills it into
the *existing* dataset without needing to re-run that full extraction --
pure DB geometry + the `slope` value already in every row, zero new
external API calls.

Run via `docker compose exec -T backend python
scripts/landslide_training/add_toe_erosion_proxy.py --rows-path ...`"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from geoalchemy2.shape import to_shape
from pyproj import Transformer
from shapely.geometry import Point
from shapely.ops import transform as shapely_transform
from shapely.strtree import STRtree
from sqlalchemy import select

from app.db.models.hydrology_features import RiverFeature
from app.db.session import get_sessionmaker
from app.plugins.hydrology_analysis.core import toe_erosion_proxy

DEFAULT_OUTPUT_DIR = Path(__file__).parent / "output"
CRS_PROJECTED = "EPSG:32643"  # matches this corridor's own config_snapshot.crs_projected


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows-path", type=Path, required=True)
    p.add_argument("--output-path", type=Path, default=None, help="defaults to <rows-path> with _toe_erosion inserted before .json")
    args = p.parse_args()
    output_path = args.output_path or args.rows_path.with_name(f"{args.rows_path.stem}_toe_erosion.json")

    rows = json.loads(args.rows_path.read_text(encoding="utf-8"))

    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        rivers = (await db.execute(select(RiverFeature))).scalars().all()
    print(f"{len(rivers)} real RiverFeature rows loaded")

    to_proj = Transformer.from_crs("EPSG:4326", CRS_PROJECTED, always_xy=True)
    river_geoms_proj = [shapely_transform(lambda x, y, z=None: to_proj.transform(x, y), to_shape(r.geom)) for r in rivers]
    tree = STRtree(river_geoms_proj)

    n_computed = 0
    for row in rows:
        x, y = to_proj.transform(row["lon"], row["lat"])
        point_proj = Point(x, y)
        idx = tree.nearest(point_proj)
        distance_to_river_m = point_proj.distance(river_geoms_proj[idx])
        mean_slope_deg = row.get("slope")
        if mean_slope_deg is None:
            row["toe_erosion_proxy"] = None
            continue
        row["toe_erosion_proxy"] = toe_erosion_proxy(distance_to_river_m, mean_slope_deg)
        n_computed += 1

    output_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {output_path} -- {n_computed}/{len(rows)} points got a real toe_erosion_proxy")


if __name__ == "__main__":
    asyncio.run(main())
