#!/usr/bin/env python
"""Operating-point calibration for the DEPLOYED scoring path.

The live engine does NOT score with the calibrated LogisticRegression model. It
scores with `compute_risk_score` -- a weighted average of normalized factors --
and flags at the `landslide_hazard_level_cutoffs` ('elevated' ~= 50). The
weights were fitted by logistic regression, but the deployed
weighted-average + cutoff combination has never had its recall/false-alarm
tradeoff measured. This script measures it, on the 172-point HMA-8m
calibration set (86 real positives / 86 road-matched negatives) -- the only
set we have with real negatives, hence the only one that can price false
alarms.

Outputs a cutoff table (recall, false-alarm rate, precision, FN, FP) for the
deployed engine, and the same for the GB/RF shadow models, so an operating
point can be chosen against an explicit missed-incident budget rather than
inherited from an unvalidated default.
"""

import asyncio
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sqlalchemy import select

from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.session import get_sessionmaker
from app.plugins.glof_risk_engine.core import FactorInput, compute_risk_score
from scripts.landslide_training.feature_combination_search_v4_hma import THRESHOLDS
from scripts.landslide_training.fit_model import (
    FACTOR_NAMES,
    build_normalized_matrix,
    impute_missing,
    spatial_block_ids,
)

OUT = Path(__file__).resolve().parent / "landslide_training" / "output"
CALIB = OUT / "kkh172_hma_rows_rain_on_snow.json"
SLIDES = OUT / "slides2023_hma_rows_rain_on_snow.json"
REPORT = OUT / "operating_point_deployed.json"


async def _deployed_config():
    sm = get_sessionmaker()
    async with sm() as db:
        seg = (
            await db.execute(
                select(AOI)
                .join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
                .join(Corridor, Corridor.id == CorridorSegment.corridor_id)
                .where(Corridor.code == "thakot_dasu_kkh")
                .limit(1)
            )
        ).scalar_one()
    c = seg.config_snapshot
    return c["landslide_hazard_thresholds"], c["landslide_hazard_weights"], c["landslide_hazard_level_cutoffs"]


def _deployed_score(row, thresholds, weights, cutoffs) -> float:
    factors = []
    for name, w in weights.items():
        t = thresholds.get(name)
        if t is None:
            continue
        raw = row.get(name)
        factors.append(FactorInput(name=name, available=raw is not None, raw_value=raw,
                                   weight=w, data_source="x", low=t["low"], high=t["high"]))
    return compute_risk_score(factors, cutoffs).overall_score


def _table(name, y, score, grid, unit=""):
    P, N = int(y.sum()), int((y == 0).sum())
    print(f"\n=== {name} (n={len(y)}: {P} real slides / {N} non-slides) ===")
    print(f"{'cutoff':>8} {'RECALL':>8} {'missed':>7} {'false alarms':>13} {'far_rate':>9} {'precision':>10}")
    print("-" * 62)
    out = []
    for c in grid:
        pred = score >= c
        tp = int((pred & (y == 1)).sum()); fn = P - tp
        fp = int((pred & (y == 0)).sum()); tn = N - fp
        rec = tp / P if P else 0.0
        far = fp / N if N else 0.0
        prec = tp / (tp + fp) if tp + fp else 0.0
        out.append(dict(cutoff=float(c), recall=round(rec, 3), fn=fn, fp=fp,
                        false_alarm_rate=round(far, 3), precision=round(prec, 3)))
        print(f"{c:>8.2f}{unit} {rec:>7.1%} {fn:>7d} {fp:>13d} {far:>8.1%} {prec:>9.1%}")
    return out


def main() -> None:
    th, wt, cut = asyncio.run(_deployed_config())
    print("deployed hazard-level cutoffs:", cut)

    calib = json.loads(CALIB.read_text())
    y = np.array([r["label"] for r in calib])
    groups = spatial_block_ids(np.array([r["lat"] for r in calib]), np.array([r["lon"] for r in calib]))

    # ---- deployed engine score on the calibration set ----
    dep = np.array([_deployed_score(r, th, wt, cut) for r in calib])
    print(f"\ndeployed score: real slides mean={dep[y==1].mean():.1f} (min {dep[y==1].min():.0f}, "
          f"max {dep[y==1].max():.0f}) | non-slides mean={dep[y==0].mean():.1f}")
    print(f"deployed-score AUC = {roc_auc_score(y, dep):.4f}")

    res = {}
    res["deployed_engine"] = _table("DEPLOYED ENGINE (compute_risk_score)", y, dep,
                                    [60, 55, 50, 45, 40, 35, 30, 25, 20])

    # ---- shadow models, out-of-fold (honest, no leakage) ----
    df, _, _ = build_normalized_matrix(calib, THRESHOLDS, FACTOR_NAMES)
    X = impute_missing(df)[0][list(FACTOR_NAMES)].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for nm, mk in (("GB", lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2,
                                                             learning_rate=0.08, random_state=42)),
                   ("RF", lambda: RandomForestClassifier(n_estimators=120, max_depth=5,
                                                         min_samples_leaf=3, random_state=42))):
        oof = np.zeros(len(y))
        for tr, te in sgkf.split(X, y, groups=groups):
            oof[te] = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        print(f"\n{nm} out-of-fold AUC = {roc_auc_score(y, oof):.4f}")
        res[f"{nm}_oof"] = _table(f"{nm} SHADOW (out-of-fold)", y, oof,
                                  [0.7, 0.6, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2])

    # ---- independent check: the 18 valid slides2023 points (positives only) ----
    slides = json.loads(SLIDES.read_text())
    sdep = np.array([_deployed_score(r, th, wt, cut) for r in slides])
    keep = [i for i, r in enumerate(slides)
            if all(r.get(f) is not None for f in ("road_proximity_km", "distance_to_fault_km", "toe_erosion_proxy"))]
    sv = sdep[keep]
    print(f"\n=== INDEPENDENT CHECK: {len(sv)} real 2023 slides with valid inputs (recall only, no negatives) ===")
    print(f"{'cutoff':>8} {'caught':>8} {'recall':>8}")
    print("-" * 26)
    ind = []
    for c in [60, 55, 50, 45, 40, 35, 30, 25, 20]:
        n = int((sv >= c).sum())
        ind.append(dict(cutoff=c, caught=n, recall=round(n / len(sv), 3)))
        print(f"{c:>8} {n:>8} {n/len(sv):>7.1%}")
    res["independent_slides2023"] = ind

    REPORT.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
