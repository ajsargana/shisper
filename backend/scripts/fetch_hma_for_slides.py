#!/usr/bin/env python
"""Fetch the HMA 8m DEM mosaic tiles covering the 2023-slide points that lie
inside the High Mountain Asia footprint but weren't part of the corridor's
cached 5-tile set. Balochistan slides (Zhob/D.I.Khan/Fort Minto cluster) are
deliberately excluded -- verified 0 HMA granules there (outside HMA region).

Reuses the exact same `fetch_hma_tiles_for_bbox` the live ingestion uses;
tiles are cached by filename, so this is idempotent and skips already-present
tiles.
"""

import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.hma_dem import fetch_hma_tiles_for_bbox

logger = logging.getLogger("fetch_hma_for_slides")

# Fetchable slide points (HMA exists, not yet downloaded). ~0.06deg bbox each.
POINTS = {
    "Skardu": (74.60, 35.69),
    "Chillas": (74.56, 35.48),
    "Hunza": (74.53, 36.26),
    "Roundu": (74.99, 35.69),
    "Torkham/Khyber": (71.10, 34.12),
}
HALF = 0.06


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    all_paths: set[str] = set()
    for name, (lon, lat) in POINTS.items():
        bbox = (lon - HALF, lat - HALF, lon + HALF, lat + HALF)
        try:
            paths = await asyncio.to_thread(fetch_hma_tiles_for_bbox, bbox)
            for p in paths:
                all_paths.add(str(p))
            logger.info("%s -> %d tile(s): %s", name, len(paths), [Path(p).name for p in paths])
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s FAILED: %s", name, exc)
    logger.info("done: %d unique HMA tiles now cached for slide points", len(all_paths))
    for p in sorted(all_paths):
        logger.info("  %s", Path(p).name)


if __name__ == "__main__":
    asyncio.run(main())
