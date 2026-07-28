"""Two diagnostics for a sane early-warning system.

A) SIGNAL DILUTION -- does blending a strong trigger (rainfall) with ~20 mostly
   static factors into one weighted average make the warning WORSE than the
   trigger alone? Measured as AUC against the 86 real slides / 86 non-slides.

B) FLAPPING -- how often does a segment cross the alarm line and cross straight
   back? An operator cannot trust a system that is 'hero one second, zero the
   next'. Measured on the real stored corridor assessments.
"""
import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "/srv/app")

from sklearn.metrics import roc_auc_score
from sqlalchemy import select

from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.risk import RiskAssessment
from app.db.session import get_sessionmaker
from app.plugins.glof_risk_engine.core import FactorInput, compute_risk_score

OUT = Path("/srv/app/scripts/landslide_training/output")

STATIC = ("slope", "curvature", "terrain_roughness", "relative_relief", "twi", "drainage_density",
          "toe_erosion_proxy", "lithology_susceptibility", "distance_to_fault_km", "road_proximity_km",
          "historical_landslide_density", "deforestation_history")
TRIGGER = ("rainfall_7d", "monthly_rainfall_anomaly", "soil_moisture", "rain_on_snow_score",
           "freeze_thaw_frequency", "seismic_activity")


async def cfg():
    sm = get_sessionmaker()
    async with sm() as db:
        seg = (await db.execute(
            select(AOI).join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
            .join(Corridor, Corridor.id == CorridorSegment.corridor_id)
            .where(Corridor.code == "thakot_dasu_kkh").limit(1))).scalar_one()
        ids = (await db.execute(
            select(AOI.id).join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
            .join(Corridor, Corridor.id == CorridorSegment.corridor_id)
            .where(Corridor.code == "thakot_dasu_kkh"))).scalars().all()
        rows = (await db.execute(
            select(RiskAssessment.aoi_id, RiskAssessment.assessed_at, RiskAssessment.overall_score)
            .where(RiskAssessment.aoi_id.in_(ids)).where(RiskAssessment.kind == "nowcast"))).all()
    c = seg.config_snapshot
    return c["landslide_hazard_thresholds"], c["landslide_hazard_weights"], c["landslide_hazard_level_cutoffs"], rows


def score_subset(row, th, wt, cut, names):
    fs = []
    for n in names:
        if n not in wt or n not in th:
            continue
        t = th[n]; v = row.get(n)
        fs.append(FactorInput(name=n, available=v is not None, raw_value=v,
                              weight=wt[n], data_source="x", low=t["low"], high=t["high"]))
    if not fs:
        return None
    return compute_risk_score(fs, cut).overall_score


def main():
    th, wt, cut, rows = asyncio.run(cfg())
    calib = json.loads((OUT / "kkh172_hma_rows_rain_on_snow.json").read_text())
    y = np.array([r["label"] for r in calib])

    print("=== A) SIGNAL DILUTION: AUC on 86 real slides vs 86 non-slides ===\n")
    full = np.array([score_subset(r, th, wt, cut, list(wt)) for r in calib])
    stat = np.array([score_subset(r, th, wt, cut, STATIC) for r in calib])
    trig = np.array([score_subset(r, th, wt, cut, TRIGGER) for r in calib])
    print(f"{'signal':<42} {'AUC':>7}")
    print("-" * 51)
    print(f"{'DEPLOYED full blend (all ~20 factors)':<42} {roc_auc_score(y, full):>7.3f}")
    print(f"{'STATIC only (terrain/geology/roads)':<42} {roc_auc_score(y, stat):>7.3f}")
    print(f"{'TRIGGER only (rain/moisture/seismic)':<42} {roc_auc_score(y, trig):>7.3f}")
    for f in ("rainfall_7d", "monthly_rainfall_anomaly", "soil_moisture"):
        v = np.array([r.get(f) if r.get(f) is not None else np.nan for r in calib], dtype=float)
        ok = ~np.isnan(v)
        print(f"{'   ' + f + ' ALONE (raw)':<42} {roc_auc_score(y[ok], v[ok]):>7.3f}")

    print(f"\nstatic score: slides {stat[y==1].mean():.1f} vs non-slides {stat[y==0].mean():.1f}"
          f"  (gap {stat[y==1].mean()-stat[y==0].mean():+.1f})")
    print(f"trigger score: slides {trig[y==1].mean():.1f} vs non-slides {trig[y==0].mean():.1f}"
          f"  (gap {trig[y==1].mean()-trig[y==0].mean():+.1f})")

    print("\n\n=== B) FLAPPING on the real corridor (stored nowcasts) ===\n")
    byseg = defaultdict(list)
    for r in rows:
        byseg[r.aoi_id].append((r.assessed_at, r.overall_score))
    print(f"{'alarm line':>11} {'crossings':>10} {'segs that flap':>15} {'worst seg flips':>16}")
    print("-" * 56)
    for line in (50, 45, 40, 35):
        tot, flappy, worst = 0, 0, 0
        for v in byseg.values():
            s = [x[1] for x in sorted(v)]
            on = [x >= line for x in s]
            cr = sum(1 for i in range(1, len(on)) if on[i] != on[i - 1])
            tot += cr
            if cr >= 2:
                flappy += 1
            worst = max(worst, cr)
        print(f"{line:>11} {tot:>10} {flappy:>10}/{len(byseg)} {worst:>16}")

    # how big is a typical day-to-day jump, vs the gap between alarm tiers?
    jumps = []
    for v in byseg.values():
        s = [x[1] for x in sorted(v)]
        jumps += [abs(s[i] - s[i - 1]) for i in range(1, len(s))]
    jumps = np.array(jumps)
    print(f"\nday-to-day score change: median {np.median(jumps):.1f}, p90 {np.percentile(jumps,90):.1f}, "
          f"max {jumps.max():.1f}")
    print(f"gap between deployed tiers (elevated 50 -> high 75) = 25 points")
    print(f"fraction of day-to-day moves that would cross a 5-point band: {(jumps>5).mean():.0%}")


if __name__ == "__main__":
    main()
