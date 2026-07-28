"""Can we validate a corridor-specific warning system with data we already have?

Needs: real slide events tied to corridor segments WITH dates (positives), and
corridor segment-days with no slide (negatives). Checks what exists.
"""
import asyncio
import sys
from collections import Counter

sys.path.insert(0, "/srv/app")

from sqlalchemy import func, select

from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.historical_events import HistoricalLandslideEvent
from app.db.session import get_sessionmaker


async def main():
    sm = get_sessionmaker()
    async with sm() as db:
        ids = (await db.execute(
            select(AOI.id).join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
            .join(Corridor, Corridor.id == CorridorSegment.corridor_id)
            .where(Corridor.code == "thakot_dasu_kkh"))).scalars().all()
        print(f"corridor segments: {len(ids)}")

        total = (await db.execute(select(func.count()).select_from(HistoricalLandslideEvent))).scalar_one()
        print(f"historical_landslide_events rows: {total}")

        cols = [c.name for c in HistoricalLandslideEvent.__table__.columns]
        print(f"columns: {cols}")

        linked = (await db.execute(
            select(func.count()).select_from(HistoricalLandslideEvent)
            .where(HistoricalLandslideEvent.nearest_segment_aoi_id.in_(ids)))).scalar_one()
        print(f"\nevents linked to a corridor segment: {linked}")

        datecol = None
        for cand in ("event_date", "occurred_at", "date", "event_datetime"):
            if cand in cols:
                datecol = getattr(HistoricalLandslideEvent, cand)
                print(f"date column: {cand}")
                break
        if datecol is None:
            print("!! no date column found")
            return

        dated = (await db.execute(
            select(func.count()).select_from(HistoricalLandslideEvent)
            .where(HistoricalLandslideEvent.nearest_segment_aoi_id.in_(ids))
            .where(datecol.isnot(None)))).scalar_one()
        print(f"corridor events WITH a date: {dated}")

        rows = (await db.execute(
            select(datecol, HistoricalLandslideEvent.nearest_segment_aoi_id)
            .where(HistoricalLandslideEvent.nearest_segment_aoi_id.in_(ids))
            .where(datecol.isnot(None)).order_by(datecol))).all()
        if rows:
            yrs = Counter(r[0].year for r in rows)
            print(f"date range: {rows[0][0].date()} .. {rows[-1][0].date()}")
            print("events per year:", dict(sorted(yrs.items())))
            print(f"distinct segments hit: {len(set(r[1] for r in rows))}")


if __name__ == "__main__":
    asyncio.run(main())
