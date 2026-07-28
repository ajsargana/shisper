"""Does the deployed score separate a real slide from an ordinary corridor day?

If real landslides score inside the everyday corridor range, then NO absolute
cutoff can work -- the fix has to be relative (per-segment anomaly), not a
different number. This compares the corridor's own score distribution against
where the 18 real 2023 slides land in it.
"""
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/srv/app")

from sqlalchemy import select

from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.risk import RiskAssessment
from app.db.session import get_sessionmaker
from app.plugins.glof_risk_engine.core import FactorInput, compute_risk_score

OUT = Path("/srv/app/scripts/landslide_training/output")


async def main() -> None:
    sm = get_sessionmaker()
    async with sm() as db:
        seg = (
            await db.execute(
                select(AOI).join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
                .join(Corridor, Corridor.id == CorridorSegment.corridor_id)
                .where(Corridor.code == "thakot_dasu_kkh").limit(1)
            )
        ).scalar_one()
        cfg = seg.config_snapshot
        th, wt, cut = (cfg["landslide_hazard_thresholds"], cfg["landslide_hazard_weights"],
                       cfg["landslide_hazard_level_cutoffs"])
        ids = (
            await db.execute(
                select(AOI.id).join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
                .join(Corridor, Corridor.id == CorridorSegment.corridor_id)
                .where(Corridor.code == "thakot_dasu_kkh")
            )
        ).scalars().all()
        rows = (
            await db.execute(
                select(RiskAssessment.aoi_id, RiskAssessment.overall_score)
                .where(RiskAssessment.aoi_id.in_(ids)).where(RiskAssessment.kind == "nowcast")
            )
        ).all()

    base = np.array([r.overall_score for r in rows])
    print(f"corridor baseline: n={len(base)} segment-days")
    for p in [50, 75, 90, 95, 99, 99.9]:
        print(f"   p{p:<5} = {np.percentile(base, p):.1f}")
    print(f"   max   = {base.max():.1f}")

    def score(row):
        fs = []
        for name, w in wt.items():
            t = th.get(name)
            if t is None:
                continue
            v = row.get(name)
            fs.append(FactorInput(name=name, available=v is not None, raw_value=v,
                                  weight=w, data_source="x", low=t["low"], high=t["high"]))
        return compute_risk_score(fs, cut).overall_score

    slides = json.loads((OUT / "slides2023_hma_rows_rain_on_snow.json").read_text())
    valid = [r for r in slides
             if all(r.get(f) is not None for f in ("road_proximity_km", "distance_to_fault_km", "toe_erosion_proxy"))]
    ss = np.array([score(r) for r in valid])
    pct = np.array([(base < s).mean() * 100 for s in ss])

    print(f"\n=== {len(valid)} real 2023 slides vs the corridor's own everyday distribution ===")
    print(f"{'#':>4} {'location':<28} {'score':>6} {'percentile of corridor baseline':>32}")
    print("-" * 74)
    order = np.argsort(-ss)
    for i in order:
        r = valid[i]
        print(f"{r.get('sno'):>4} {(r.get('location') or '')[:28]:<28} {ss[i]:>6.1f} {pct[i]:>29.1f}%")

    print(f"\nreal slides: median score {np.median(ss):.1f}, median percentile {np.median(pct):.0f}%")
    print(f"corridor everyday median: {np.median(base):.1f}")
    print(f"\nreal slides scoring BELOW the corridor's everyday median: "
          f"{(ss < np.median(base)).sum()}/{len(ss)}")
    print(f"real slides above corridor p90 ({np.percentile(base,90):.1f}): {(ss > np.percentile(base,90)).sum()}/{len(ss)}")
    print(f"real slides above corridor p99 ({np.percentile(base,99):.1f}): {(ss > np.percentile(base,99)).sum()}/{len(ss)}")


if __name__ == "__main__":
    asyncio.run(main())
