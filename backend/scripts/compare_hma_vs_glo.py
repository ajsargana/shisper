#!/usr/bin/env python
"""Clean DEM-isolation comparison: HMA-8m vs GLO-30 on the SAME 172 points.

The GLO rows (kkh172_glo_swap_rows.jsonl, from matched_glo_terrain_swap.py)
differ from the HMA rows in the 8 DEM-derived factors ONLY -- every dynamic
factor is byte-identical, carried over rather than re-fetched. So any delta in
AUC / weights here is attributable to the DEM and nothing else.

Reports, for L2 (LogisticRegression, the live interpretable model) and the GB/RF
shadow models: spatially-blocked 5-fold OOF AUC, plus the per-factor calibrated
weight vector for L2 and how much each DEM-derived factor's weight moved.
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
HMA_ROWS = OUT / "kkh172_hma_rows_rain_on_snow.json"
GLO_ROWS = OUT / "kkh172_glo_swap_rows.jsonl"
REPORT = OUT / "hma_vs_glo_dem_isolation.json"

DEM_DERIVED = (
    "slope", "curvature", "terrain_roughness", "relative_relief", "twi",
    "drainage_density", "toe_erosion_proxy", "slope_stability_factor",
)


def _design(rows):
    df, y, avail = build_normalized_matrix(rows, THRESHOLDS, FACTOR_NAMES)
    filled, medians = impute_missing(df)
    return filled[list(FACTOR_NAMES)].to_numpy(), y, avail


def _oof(X, y, groups, make):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    yt, yp, coefs = [], [], []
    for tr, te in sgkf.split(X, y, groups=groups):
        m = make().fit(X[tr], y[tr])
        if hasattr(m, "coef_"):
            coefs.append(np.abs(m.coef_[0]))
        yt.extend(y[te])
        yp.extend(m.predict_proba(X[te])[:, 1])
    return np.array(yt), np.array(yp), (np.mean(coefs, axis=0) if coefs else None)


def _at_half(yt, yp):
    tn, fp, fn, tp = confusion_matrix(yt, (yp >= 0.5).astype(int), labels=[0, 1]).ravel()
    return dict(tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn),
                recall=round(tp / (tp + fn), 3) if tp + fn else 0.0,
                precision=round(tp / (tp + fp), 3) if tp + fp else 0.0)


def main() -> None:
    hma = json.loads(HMA_ROWS.read_text(encoding="utf-8"))
    glo = [json.loads(l) for l in GLO_ROWS.read_text(encoding="utf-8").splitlines() if l.strip()]

    # align on the intersection of point_ids so the comparison is strictly paired
    gmap = {r["point_id"]: r for r in glo}
    paired = [(h, gmap[h["point_id"]]) for h in hma if h["point_id"] in gmap]
    hrows = [h for h, _ in paired]
    grows = [g for _, g in paired]
    print(f"paired points: {len(paired)} of {len(hma)} HMA rows ({len(glo)} GLO rows available)")
    if len(paired) < len(hma):
        print(f"  NOTE: {len(hma) - len(paired)} HMA points had no GLO row (swap incomplete/failed) -- excluded from BOTH sides")

    Xh, yh, availh = _design(hrows)
    Xg, yg, availg = _design(grows)
    assert (yh == yg).all(), "label mismatch between paired rows"
    groups = spatial_block_ids(np.array([r["lat"] for r in hrows]), np.array([r["lon"] for r in hrows]))

    models = {
        "L2_logreg": lambda: LogisticRegression(max_iter=2000),
        "GB_shadow": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2,
                                                        learning_rate=0.08, random_state=42),
        "RF_shadow": lambda: RandomForestClassifier(n_estimators=120, max_depth=5,
                                                    min_samples_leaf=3, random_state=42),
    }

    results, weights = {}, {}
    for name, mk in models.items():
        yth, yph, ch = _oof(Xh, yh, groups, mk)
        ytg, ypg, cg = _oof(Xg, yg, groups, mk)
        auc_h, auc_g = roc_auc_score(yth, yph), roc_auc_score(ytg, ypg)
        results[name] = dict(
            hma_auc=round(float(auc_h), 4), glo_auc=round(float(auc_g), 4),
            delta_auc=round(float(auc_h - auc_g), 4),
            hma_at_0p5=_at_half(yth, yph), glo_at_0p5=_at_half(ytg, ypg),
        )
        if ch is not None:
            weights[name] = {
                "hma": {FACTOR_NAMES[i]: round(float(ch[i] / ch.sum()), 4) for i in range(len(FACTOR_NAMES))},
                "glo": {FACTOR_NAMES[i]: round(float(cg[i] / cg.sum()), 4) for i in range(len(FACTOR_NAMES))},
            }

    print("\n=== DEM isolation: HMA-8m vs GLO-30, same %d points, dynamic factors identical ===" % len(paired))
    print(f"{'model':<12} {'HMA AUC':>8} {'GLO AUC':>8} {'delta':>8}   {'HMA FN/FP':>10} {'GLO FN/FP':>10}")
    print("-" * 66)
    for name, r in results.items():
        h, g = r["hma_at_0p5"], r["glo_at_0p5"]
        print(f"{name:<12} {r['hma_auc']:>8.4f} {r['glo_auc']:>8.4f} {r['delta_auc']:>+8.4f}   "
              f"{str(h['fn'])+'/'+str(h['fp']):>10} {str(g['fn'])+'/'+str(g['fp']):>10}")

    if "L2_logreg" in weights:
        w = weights["L2_logreg"]
        print("\n=== L2 normalized weights: DEM-derived factors (the only ones that could move) ===")
        print(f"{'factor':<26} {'HMA':>8} {'GLO':>8} {'delta':>8}")
        print("-" * 54)
        for f in DEM_DERIVED:
            print(f"{f:<26} {w['hma'][f]:>8.4f} {w['glo'][f]:>8.4f} {w['hma'][f]-w['glo'][f]:>+8.4f}")
        print("\n=== carried-over factors (should barely move; any drift is refit noise) ===")
        others = [f for f in FACTOR_NAMES if f not in DEM_DERIVED]
        drift = sorted(others, key=lambda f: -abs(w["hma"][f] - w["glo"][f]))[:6]
        for f in drift:
            print(f"{f:<26} {w['hma'][f]:>8.4f} {w['glo'][f]:>8.4f} {w['hma'][f]-w['glo'][f]:>+8.4f}")

    # raw slope agreement, a direct read on what the DEM actually changed
    sh = np.array([r.get("slope") for r in hrows], dtype=float)
    sg = np.array([r.get("slope") for r in grows], dtype=float)
    ok = ~(np.isnan(sh) | np.isnan(sg))
    print(f"\nslope: HMA mean={sh[ok].mean():.1f} deg, GLO mean={sg[ok].mean():.1f} deg, "
          f"mean|diff|={np.abs(sh[ok]-sg[ok]).mean():.1f} deg, corr={np.corrcoef(sh[ok], sg[ok])[0,1]:.3f}")

    REPORT.write_text(json.dumps(dict(n_paired=len(paired), results=results, l2_weights=weights.get("L2_logreg"),
                                      availability_hma=availh, availability_glo=availg), indent=2))
    print(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
