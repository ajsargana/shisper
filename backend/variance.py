"""Where does the deployed score's variation actually come from?

If the score is mostly BETWEEN segments (static terrain), it ranks places, not
days -- useless for early warning on a corridor where every segment is steep.
If it varies WITHIN a segment over time, there's a temporal signal to threshold
against that segment's own baseline.
"""
import asyncio
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "/srv/app")

from sqlalchemy import select

from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.risk import RiskAssessment
from app.db.session import get_sessionmaker


async def main() -> None:
    sm = get_sessionmaker()
    async with sm() as db:
        ids = (
            await db.execute(
                select(AOI.id).join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
                .join(Corridor, Corridor.id == CorridorSegment.corridor_id)
                .where(Corridor.code == "thakot_dasu_kkh")
            )
        ).scalars().all()
        rows = (
            await db.execute(
                select(RiskAssessment.aoi_id, RiskAssessment.assessed_at, RiskAssessment.overall_score)
                .where(RiskAssessment.aoi_id.in_(ids)).where(RiskAssessment.kind == "nowcast")
            )
        ).all()

    byseg = defaultdict(list)
    byday = defaultdict(list)
    for r in rows:
        byseg[r.aoi_id].append(r.overall_score)
        byday[r.assessed_at.date()].append(r.overall_score)

    allv = np.array([r.overall_score for r in rows])
    seg_means = np.array([np.mean(v) for v in byseg.values()])
    within = np.array([np.std(v) for v in byseg.values()])
    day_means = np.array([np.mean(v) for v in byday.values()])

    print(f"n={len(allv)} segment-days, {len(byseg)} segments, {len(byday)} days")
    print(f"\ntotal score std              = {allv.std():.2f}")
    print(f"BETWEEN-segment std (terrain)= {seg_means.std():.2f}   <- ranks places")
    print(f"WITHIN-segment std (time)    = {within.mean():.2f}   <- ranks days")
    print(f"BETWEEN-day std (weather)    = {day_means.std():.2f}   <- whole corridor moves together")

    vb = seg_means.var(); vw = (within ** 2).mean()
    print(f"\nvariance share: between-segment {vb/(vb+vw):.0%}, within-segment {vw/(vb+vw):.0%}")

    print(f"\nper-day corridor mean (all segments move together?):")
    for d in sorted(byday)[:20]:
        v = np.array(byday[d])
        print(f"   {d}  mean={v.mean():5.1f}  std={v.std():4.1f}  min={v.min():5.1f} max={v.max():5.1f}")


if __name__ == "__main__":
    asyncio.run(main())
