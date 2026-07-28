#!/usr/bin/env python
"""Audit every factor's normalization for saturation, propose data-driven
thresholds, and re-measure the model with them.

A factor whose calibrated [low, high] window sits far below the real data range
normalizes to a constant (`normalize` clamps to [0,1]), so it contributes ZERO
variance and the fit assigns it ~zero weight -- a dead factor that still looks
present in the config. Two were found this way (terrain_roughness high=15 vs a
real 1.6-620 range; relative_relief high=300 vs 15-4527).

Proposed thresholds use the observed p5/p95 of the real calibration data,
preserving each factor's inversion (low > high) where the existing config
declares one. That is a disclosed, data-driven rescale -- not a fitted
parameter -- and it is measured here before being proposed for the live config.

Re-measures L2 (LogisticRegression), GB and RF with spatially-blocked 5-fold CV,
old thresholds vs new.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from scripts.landslide_training.feature_combination_search_v4_hma import THRESHOLDS
from scripts.landslide_training.fit_model import (
    FACTOR_NAMES,
    build_normalized_matrix,
    impute_missing,
    spatial_block_ids,
)

OUT = Path(__file__).resolve().parent / "landslide_training" / "output"
CALIB = OUT / "kkh172_hma_rows_rain_on_snow.json"
REPORT = OUT / "threshold_audit_and_remeasure.json"

SAT_TOL = 1e-9


def main() -> None:
    rows = json.loads(CALIB.read_text(encoding="utf-8"))
    y = np.array([r["label"] for r in rows])
    groups = spatial_block_ids(np.array([r["lat"] for r in rows]), np.array([r["lon"] for r in rows]))

    # ---------- 1) audit ----------
    print("=== saturation audit (calibration set, n=%d) ===" % len(rows))
    print(f"{'factor':<28} {'low':>9} {'high':>9} {'data min':>10} {'data max':>10} "
          f"{'norm std':>9} {'sat@0':>6} {'sat@1':>6}")
    print("-" * 96)
    df, _, _ = build_normalized_matrix(rows, THRESHOLDS, FACTOR_NAMES)
    audit, dead = {}, []
    for f in FACTOR_NAMES:
        raw = [r.get(f) for r in rows if r.get(f) is not None]
        t = THRESHOLDS[f]
        col = df[f].dropna()
        std = float(col.std()) if len(col) else 0.0
        s0 = float((col <= SAT_TOL).mean()) if len(col) else 0.0
        s1 = float((col >= 1 - SAT_TOL).mean()) if len(col) else 0.0
        audit[f] = dict(low=t["low"], high=t["high"],
                        data_min=min(raw) if raw else None, data_max=max(raw) if raw else None,
                        norm_std=round(std, 4), sat_at_0=round(s0, 3), sat_at_1=round(s1, 3),
                        n=len(raw))
        flag = ""
        if len(col) and std < 0.05:
            flag = "  <-- DEAD"
            dead.append(f)
        elif len(col) and (s0 + s1) > 0.85:
            flag = "  <-- near-dead"
            dead.append(f)
        print(f"{f:<28} {t['low']:>9.3g} {t['high']:>9.3g} "
              f"{(min(raw) if raw else float('nan')):>10.3g} {(max(raw) if raw else float('nan')):>10.3g} "
              f"{std:>9.4f} {s0:>6.2f} {s1:>6.2f}{flag}")

    print(f"\ndead / near-dead: {dead}")

    # ---------- 2) propose data-driven thresholds ----------
    NEW = {}
    for f in FACTOR_NAMES:
        t = THRESHOLDS[f]
        raw = np.array([r.get(f) for r in rows if r.get(f) is not None], dtype=float)
        if len(raw) < 20:
            NEW[f] = t
            continue
        lo_p, hi_p = np.percentile(raw, 5), np.percentile(raw, 95)
        if lo_p == hi_p:
            NEW[f] = t
            continue
        inverted = t["low"] > t["high"]
        NEW[f] = {"low": float(hi_p), "high": float(lo_p)} if inverted else {"low": float(lo_p), "high": float(hi_p)}

    print("\n=== proposed rescale (only factors whose window actually moves) ===")
    print(f"{'factor':<28} {'old low':>10} {'old high':>10} {'new low':>10} {'new high':>10}")
    print("-" * 74)
    for f in FACTOR_NAMES:
        o, n = THRESHOLDS[f], NEW[f]
        if abs(o["low"] - n["low"]) > 1e-9 or abs(o["high"] - n["high"]) > 1e-9:
            print(f"{f:<28} {o['low']:>10.3g} {o['high']:>10.3g} {n['low']:>10.3g} {n['high']:>10.3g}")

    dfn, _, _ = build_normalized_matrix(rows, NEW, FACTOR_NAMES)
    print("\n=== variance recovered ===")
    print(f"{'factor':<28} {'old std':>9} {'new std':>9}")
    print("-" * 50)
    for f in FACTOR_NAMES:
        a, b = df[f].dropna().std(), dfn[f].dropna().std()
        if (a or 0) < 0.12 or abs((b or 0) - (a or 0)) > 0.03:
            print(f"{f:<28} {(a or 0):>9.4f} {(b or 0):>9.4f}")

    # ---------- 3) re-measure ----------
    Xo = impute_missing(df)[0][list(FACTOR_NAMES)].to_numpy()
    Xn = impute_missing(dfn)[0][list(FACTOR_NAMES)].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    def oof(X, mk):
        yt, yp = np.zeros(len(y)), np.zeros(len(y))
        for tr, te in sgkf.split(X, y, groups=groups):
            m = mk().fit(X[tr], y[tr])
            yt[te] = y[te]
            yp[te] = m.predict_proba(X[te])[:, 1]
        return yt, yp

    models = {
        "L2_logreg": lambda: LogisticRegression(max_iter=3000),
        "GB": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2,
                                                 learning_rate=0.08, random_state=42),
        "RF": lambda: RandomForestClassifier(n_estimators=120, max_depth=5,
                                             min_samples_leaf=3, random_state=42),
    }
    print("\n=== re-measured, spatially-blocked 5-fold OOF ===")
    print(f"{'model':<12} {'AUC old':>9} {'AUC new':>9} {'delta':>8}   {'FN/FP old':>11} {'FN/FP new':>11}")
    print("-" * 68)
    res = {}
    for nm, mk in models.items():
        yt, po = oof(Xo, mk)
        _, pn = oof(Xn, mk)
        ao, an = roc_auc_score(yt, po), roc_auc_score(yt, pn)
        def fnfp(p):
            tn, fp, fn, tp = confusion_matrix(yt, (p >= 0.5).astype(int), labels=[0, 1]).ravel()
            return fn, fp
        fo, fpo = fnfp(po)
        fn_, fpn = fnfp(pn)
        res[nm] = dict(auc_old=round(ao, 4), auc_new=round(an, 4), delta=round(an - ao, 4),
                       fn_old=int(fo), fp_old=int(fpo), fn_new=int(fn_), fp_new=int(fpn))
        print(f"{nm:<12} {ao:>9.4f} {an:>9.4f} {an-ao:>+8.4f}   {f'{fo}/{fpo}':>11} {f'{fn_}/{fpn}':>11}")

    REPORT.write_text(json.dumps(dict(audit=audit, dead_or_near_dead=dead,
                                      proposed_thresholds=NEW, remeasure=res,
                                      note="p5/p95 rescale of the calibration data; inversion preserved. "
                                           "Proposal only -- not applied to any live config."),
                                 indent=2))
    print(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
