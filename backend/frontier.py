import json, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, confusion_matrix
from scripts.landslide_training.fit_model import build_normalized_matrix, impute_missing, spatial_block_ids, FACTOR_NAMES
import scripts.landslide_training.feature_combination_search_v4_hma as V

OUT = Path("scripts/landslide_training/output")
rows = json.loads((OUT / "kkh172_hma_rows_rain_on_snow.json").read_text())
labels = np.array([r["label"] for r in rows])
groups = spatial_block_ids(np.array([r["lat"] for r in rows]), np.array([r["lon"] for r in rows]))
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

# ---- full 22-factor design (deployed-style L2) ----
dff, _, _ = build_normalized_matrix(rows, V.THRESHOLDS, FACTOR_NAMES)
Xfull = impute_missing(dff)[0][list(FACTOR_NAMES)].to_numpy()

# ---- the search's design: dem_composite(PCA) + soil_moisture + slope_stability + best optional set ----
dem_comp = V._build_dem_composite(rows)
base_df = impute_missing(build_normalized_matrix(rows, V.THRESHOLDS, V.BASE_SINGLE)[0])[0]
x_fixed = np.column_stack([base_df[list(V.BASE_SINGLE)].to_numpy(), dem_comp])
opt_df = impute_missing(build_normalized_matrix(rows, V.THRESHOLDS, V.OPTIONAL_POOL)[0])[0]
opt_mat = opt_df[list(V.OPTIONAL_POOL)].to_numpy()
oidx = {n: i for i, n in enumerate(V.OPTIONAL_POOL)}
def design(optnames):
    return np.column_stack([x_fixed, opt_mat[:, [oidx[n] for n in optnames]]])

# best L2 and best GB optional sets (from the 49k search top combos)
L2_BEST = ["bare_soil_index","historical_landslide_density","insar_deformation","monthly_rainfall_anomaly","rainfall_7d","toe_erosion_proxy","vegetation_loss"]
GB_BEST = ["deforestation_history","distance_to_fault_km","historical_landslide_density","insar_deformation","monthly_rainfall_anomaly","seismic_activity"]

def oof(X, mk, cw=None):
    t, p = [], []
    for tr, te in sgkf.split(X, labels, groups=groups):
        m = mk(cw); m.fit(X[tr], labels[tr]); t.extend(labels[te]); p.extend(m.predict_proba(X[te])[:, 1])
    return np.array(t), np.array(p)

def mkL2(cw): return LogisticRegression(max_iter=2000, class_weight=cw)
def mkGB(cw): return GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.08, random_state=42)
def mkRF(cw): return RandomForestClassifier(n_estimators=120, max_depth=5, min_samples_leaf=3, random_state=42, class_weight=cw)

def frontier(name, yt, yp):
    auc = roc_auc_score(yt, yp)
    P = int(yt.sum()); Nn = int((yt == 0).sum())
    # best-balance operating point: minimize total errors FN+FP
    best = None
    for thr in np.linspace(0.05, 0.95, 91):
        pr = (yp >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, pr, labels=[0,1]).ravel()
        tot = fn + fp
        if best is None or tot < best[0]:
            best = (tot, thr, tp, fn, fp, tn)
    # also the operating point at recall>=0.90 with fewest FP
    cand = []
    for thr in np.linspace(0.05, 0.95, 181):
        pr = (yp >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(yt, pr, labels=[0,1]).ravel()
        rec = tp / P
        if rec >= 0.90: cand.append((fp, thr, tp, fn, fp, tn))
    hr = min(cand) if cand else None
    tot, thr, tp, fn, fp, tn = best
    print("%-26s AUC=%.3f | min-errors@thr%.2f: FN=%d FP=%d (tot=%d, rec=%.2f prec=%.2f)" % (
        name, auc, thr, fn, fp, tot, tp/P, tp/(tp+fp) if tp+fp else 0), end="")
    if hr:
        _, thr2, tp2, fn2, fp2, tn2 = hr
        print(" || recall>=.90@thr%.2f: FN=%d FP=%d" % (thr2, fn2, fp2))
    else:
        print(" || recall>=.90: unreachable")

print("n=172 (86 pos / 86 neg). 'gold' = low FN AND low FP simultaneously -> needs higher AUC.\n")
yt, yp = oof(Xfull, mkL2); frontier("L2 full-22 (deployed)", yt, yp)
yt, yp = oof(design(L2_BEST), mkL2); frontier("L2 best-subset (search)", yt, yp)
yt, yp = oof(design(GB_BEST), mkGB); frontier("GB best-subset (search)", yt, yp)
yt, yp = oof(design(GB_BEST), mkRF); frontier("RF best-subset", yt, yp)
yt, yp = oof(Xfull, mkGB); frontier("GB full-22", yt, yp)
