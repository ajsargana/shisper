"""What does each cutoff actually fire on, on the REAL corridor?

The 172-point calibration set is 50% landslides by construction. The live
corridor is not: on any given day almost every segment is a non-event. So a
'40% false-alarm rate' on the balanced set means something very different in
operation. This measures the real alarm load from the actual stored
assessments.
"""
import asyncio
import sys
from collections import defaultdict

sys.path.insert(0, "/srv/app")

from sqlalchemy import func, select

from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.risk import RiskAssessment
from app.db.session import get_sessionmaker

CUTS = [50, 45, 40, 35, 30, 25]


async def main() -> None:
    sm = get_sessionmaker()
    async with sm() as db:
        seg_aois = (
            await db.execute(
                select(AOI.id)
                .join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
                .join(Corridor, Corridor.id == CorridorSegment.corridor_id)
                .where(Corridor.code == "thakot_dasu_kkh")
            )
        ).scalars().all()
        print(f"corridor segments: {len(seg_aois)}")

        rows = (
            await db.execute(
                select(RiskAssessment.aoi_id, RiskAssessment.assessed_at,
                       RiskAssessment.overall_score, RiskAssessment.risk_level, RiskAssessment.kind)
                .where(RiskAssessment.aoi_id.in_(seg_aois))
                .where(RiskAssessment.method_version.like("%landslide%"))
            )
        ).all()
        if not rows:
            rows = (
                await db.execute(
                    select(RiskAssessment.aoi_id, RiskAssessment.assessed_at,
                           RiskAssessment.overall_score, RiskAssessment.risk_level, RiskAssessment.kind)
                    .where(RiskAssessment.aoi_id.in_(seg_aois))
                )
            ).all()
        print(f"stored assessments: {len(rows)}")
        if not rows:
            return

        now = [r for r in rows if r.kind == "nowcast"]
        print(f"  nowcast={len(now)}  forecast={len(rows)-len(now)}")

        # latest assessment per segment (the operational snapshot)
        latest = {}
        for r in now or rows:
            if r.aoi_id not in latest or r.assessed_at > latest[r.aoi_id].assessed_at:
                latest[r.aoi_id] = r
        L = list(latest.values())
        scores = sorted(r.overall_score for r in L)
        print(f"\n=== LATEST snapshot: {len(L)} segments ===")
        print(f"score min={scores[0]:.1f} median={scores[len(scores)//2]:.1f} max={scores[-1]:.1f}")
        print(f"{'cutoff':>7} {'segments firing':>16} {'% of corridor':>14}")
        print("-" * 40)
        for c in CUTS:
            n = sum(1 for s in scores if s >= c)
            print(f"{c:>7} {n:>16} {n/len(scores):>13.0%}")

        # across the whole stored history: per-day alarm load
        byday = defaultdict(list)
        for r in (now or rows):
            byday[r.assessed_at.date()].append(r.overall_score)
        days = sorted(byday)
        print(f"\n=== ACROSS HISTORY: {len(days)} days, {len(now or rows)} segment-assessments ===")
        print(f"{'cutoff':>7} {'segment-days firing':>21} {'% of all':>10} {'avg segs/day':>13} {'days with >30% firing':>22}")
        print("-" * 78)
        tot = sum(len(v) for v in byday.values())
        for c in CUTS:
            fire = sum(1 for v in byday.values() for s in v if s >= c)
            perday = [sum(1 for s in v if s >= c) / len(v) for v in byday.values()]
            noisy = sum(1 for p in perday if p > 0.30)
            print(f"{c:>7} {fire:>21} {fire/tot:>9.0%} {fire/len(days):>13.1f} {noisy:>17} /{len(days)}")


if __name__ == "__main__":
    asyncio.run(main())
