"""How many reanalysis cells must we backfill to validate on the FULL regional
event set (not just the 14 corridor-linked ones)?

Sources: 86 real COOLR positives + 86 road-matched negatives (the calibration
set), the 26 landslides2023 points, and the 14 corridor events. Negatives matter
too -- they are matched locations that did NOT slide, so they price the alarm
load at comparable sites rather than over 21 years of one corridor.
"""
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/srv/app")

from sqlalchemy import select

from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.historical_events import HistoricalLandslideEvent
from app.db.session import get_sessionmaker

OUT = Path("/srv/app/scripts/landslide_training/output")
GRID = 0.1


def cell(lat, lon):
    return (round(round(lat / GRID) * GRID, 4), round(round(lon / GRID) * GRID, 4))


async def main():
    pts = []
    calib = json.loads((OUT / "kkh172_hma_rows_rain_on_snow.json").read_text())
    for r in calib:
        pts.append((r["lat"], r["lon"], "calib_pos" if r["label"] == 1 else "calib_neg", r.get("reference_date")))
    slides = json.loads((OUT / "slides2023_hma_rows_rain_on_snow.json").read_text())
    for r in slides:
        pts.append((r["lat"], r["lon"], "slides2023", r.get("reference_date")))

    sm = get_sessionmaker()
    async with sm() as db:
        ids = (await db.execute(
            select(CorridorSegment.aoi_id).join(Corridor, Corridor.id == CorridorSegment.corridor_id)
            .where(Corridor.code == "thakot_dasu_kkh"))).scalars().all()
        evs = (await db.execute(
            select(HistoricalLandslideEvent)
            .where(HistoricalLandslideEvent.nearest_segment_aoi_id.in_(ids))
            .where(HistoricalLandslideEvent.event_date.isnot(None)))).scalars().all()
        segs = (await db.execute(
            select(AOI.centroid.ST_Y().label("lat"), AOI.centroid.ST_X().label("lon"))
            .join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
            .join(Corridor, Corridor.id == CorridorSegment.corridor_id)
            .where(Corridor.code == "thakot_dasu_kkh"))).all()

    from geoalchemy2.shape import to_shape
    for e in evs:
        g = to_shape(e.geom)
        pts.append((g.y, g.x, "corridor_event", e.event_date.isoformat()))

    corridor_cells = {cell(float(s.lat), float(s.lon)) for s in segs}

    print("source counts:", dict(Counter(p[2] for p in pts)))
    dated = [p for p in pts if p[3]]
    print(f"points with dates: {len(dated)}/{len(pts)}")

    cells = {cell(p[0], p[1]) for p in dated}
    new = cells - corridor_cells
    print(f"\nunique {GRID}deg cells for all dated points: {len(cells)}")
    print(f"   already backfilled (corridor): {len(cells & corridor_cells)}")
    print(f"   NEW cells to fetch:            {len(new)}")
    print(f"   -> at 4 cells/request: {-(-len(new)//4)} requests")

    lats = [p[0] for p in dated]; lons = [p[1] for p in dated]
    print(f"\nspatial extent: lat {min(lats):.2f}..{max(lats):.2f}, lon {min(lons):.2f}..{max(lons):.2f}")
    # how many events per cell (shared cells mean shared weather)
    c = Counter(cell(p[0], p[1]) for p in dated)
    print(f"points per cell: max={max(c.values())} median={sorted(c.values())[len(c)//2]}")
    by = Counter(p[2] for p in dated)
    print("dated by source:", dict(by))


asyncio.run(main())
