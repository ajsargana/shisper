#!/usr/bin/env python
"""Score the landslides2023 points with ALL THREE models on real HMA-8m
per-point factors (from extract_slides2023_hma.py) -- not terrain borrowed
from a distant corridor segment.

Models:
  * L2 (deployed weighted-engine): the live `compute_risk_score` weighted-
    normalization with the corridor's *deployed* thresholds/weights/cutoffs.
    Interpretable; ~20 live factors (slope_stability_factor + rain_on_snow_score
    are calibration-only and not in the deployed weight vector).
  * GB (Gradient Boosting) and RF (Random Forest): the shadow models, trained
    here on the 172-point HMA-8m calibration set (86 pos / 86 neg), all 22
    factors, normalized with the calibration THRESHOLDS and imputed with the
    TRAINING medians (test points reuse training medians -- no leakage).

Every landslides2023 point is a KNOWN real landslide (label=1), so the question
is recall: which models flag each site as elevated-or-above / prob>=0.5, and how
often do the three agree.
"""

import asyncio
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.session import get_sessionmaker
from app.plugins.glof_risk_engine.core import FactorInput, compute_risk_score
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

from scripts.landslide_training.feature_combination_search_v4_hma import THRESHOLDS
from scripts.landslide_training.fit_model import (
    FACTOR_NAMES,
    build_normalized_matrix,
    impute_missing,
)

OUT = Path(__file__).resolve().parent / "landslide_training" / "output"
CALIB = OUT / "kkh172_hma_rows_rain_on_snow.json"
# rain_on_snow backfilled variant (add_rain_on_snow_feature.py) -- matches the
# calibration set, which also carries the factor; falling back to the raw JSONL
# would feed GB/RF an imputed median for a factor they were trained on.
TEST = OUT / "slides2023_hma_rows_rain_on_snow.json"
REPORT = Path(__file__).resolve().parent / "score_slides2023_allmodels.json"

L2_FLAG_LEVELS = ("elevated", "high", "critical")


async def _deployed_config() -> tuple[dict, dict, dict]:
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
    cfg = seg.config_snapshot
    return (
        cfg["landslide_hazard_thresholds"],
        cfg["landslide_hazard_weights"],
        cfg["landslide_hazard_level_cutoffs"],
    )


def _l2_score(row: dict, thresholds: dict, weights: dict, cutoffs: dict):
    factors = []
    for name, weight in weights.items():
        t = thresholds.get(name)
        if t is None:
            continue
        raw = row.get(name)
        factors.append(
            FactorInput(
                name=name,
                available=raw is not None,
                raw_value=raw,
                weight=weight,
                data_source="hma8m_extracted",
                low=t["low"],
                high=t["high"],
            )
        )
    res = compute_risk_score(factors, cutoffs)
    return res.overall_score, res.risk_level, res.confidence_pct


def main() -> None:
    if not TEST.exists():
        raise SystemExit(f"no test rows yet at {TEST} -- extraction not finished")
    thresholds_dep, weights_dep, cutoffs = asyncio.run(_deployed_config())
    calib = json.loads(CALIB.read_text())
    raw = TEST.read_text()
    test = json.loads(raw) if TEST.suffix == ".json" else [json.loads(l) for l in raw.splitlines() if l.strip()]

    # ---- GB / RF: train on 172 HMA rows, normalize with calibration THRESHOLDS,
    #      impute test points with TRAINING medians (no leakage) ----
    dfc, yc, _ = build_normalized_matrix(calib, THRESHOLDS, FACTOR_NAMES)
    filled_c, medians = impute_missing(dfc)
    Xc = filled_c[list(FACTOR_NAMES)].to_numpy()

    dft, _, _ = build_normalized_matrix(test, THRESHOLDS, FACTOR_NAMES)
    for name in FACTOR_NAMES:
        dft[name] = dft[name].fillna(medians[name])
    Xt = dft[list(FACTOR_NAMES)].to_numpy()

    gb = GradientBoostingClassifier(
        n_estimators=100, max_depth=2, learning_rate=0.08, random_state=42
    ).fit(Xc, yc)
    rf = RandomForestClassifier(
        n_estimators=120, max_depth=5, min_samples_leaf=3, random_state=42
    ).fit(Xc, yc)
    gbp = gb.predict_proba(Xt)[:, 1]
    rfp = rf.predict_proba(Xt)[:, 1]

    rows_out = []
    for i, row in enumerate(test):
        s, lvl, conf = _l2_score(row, thresholds_dep, weights_dep, cutoffs)
        l2_flag = lvl in L2_FLAG_LEVELS
        gb_flag = bool(gbp[i] >= 0.5)
        rf_flag = bool(rfp[i] >= 0.5)
        rows_out.append(
            dict(
                sno=row.get("sno"),
                location=row.get("location"),
                lat=row["lat"],
                lon=row["lon"],
                date=str(row.get("reference_date"))[:10],
                slope=row.get("slope"),
                rainfall_7d=row.get("rainfall_7d"),
                l2_score=round(s, 1),
                l2_level=lvl,
                l2_conf=round(conf, 0),
                l2_flag=l2_flag,
                gb_prob=round(float(gbp[i]), 3),
                gb_flag=gb_flag,
                rf_prob=round(float(rfp[i]), 3),
                rf_flag=rf_flag,
                agree=int(l2_flag) + int(gb_flag) + int(rf_flag),
            )
        )

    n = len(rows_out)
    l2_hits = sum(r["l2_flag"] for r in rows_out)
    gb_hits = sum(r["gb_flag"] for r in rows_out)
    rf_hits = sum(r["rf_flag"] for r in rows_out)
    unan = sum(1 for r in rows_out if r["agree"] == 3)
    none = sum(1 for r in rows_out if r["agree"] == 0)

    report = dict(
        n_points=n,
        note="all landslides2023 points are known real slides (label=1); metric is recall",
        recall={
            "L2_deployed": f"{l2_hits}/{n}",
            "GB_shadow": f"{gb_hits}/{n}",
            "RF_shadow": f"{rf_hits}/{n}",
        },
        agreement={"unanimous_flag": unan, "unanimous_miss": none},
        points=rows_out,
    )
    REPORT.write_text(json.dumps(report, indent=2, default=str))

    print(f"\nlandslides2023 -- all-models recall on {n} known real slides (HMA-8m per-point factors)")
    print(f"  L2 (deployed engine, elevated+): {l2_hits}/{n}")
    print(f"  GB (shadow, prob>=0.5)         : {gb_hits}/{n}")
    print(f"  RF (shadow, prob>=0.5)         : {rf_hits}/{n}")
    print(f"  unanimous flag: {unan}/{n}   unanimous miss: {none}/{n}\n")
    hdr = f"{'#':>3} {'location':<26} {'date':<10} {'L2score':>7} {'L2lvl':<9} {'GB':>5} {'RF':>5} {'agree':>5}"
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(rows_out, key=lambda x: -x["agree"]):
        loc = (r["location"] or "")[:26]
        print(
            f"{r['sno']:>3} {loc:<26} {r['date']:<10} {r['l2_score']:>7} {r['l2_level']:<9} "
            f"{r['gb_prob']:>5} {r['rf_prob']:>5} {r['agree']:>5}"
        )
    print(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
