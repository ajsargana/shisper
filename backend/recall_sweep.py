import json, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import recall_score, precision_score, roc_auc_score, fbeta_score, confusion_matrix
from scripts.landslide_training.fit_model import build_normalized_matrix, impute_missing, spatial_block_ids, FACTOR_NAMES
import scripts.landslide_training.feature_combination_search_v4_hma as V

OUT = Path("scripts/landslide_training/output")
rows = json.loads((OUT / "kkh172_hma_rows_rain_on_snow.json").read_text())
cur = json.loads((OUT / "kkh172_hma.json").read_text())["current_weights"]
total_cur = sum(cur.values())
labels = np.array([r["label"] for r in rows])
groups = spatial_block_ids(np.array([r["lat"] for r in rows]), np.array([r["lon"] for r in rows]))
df, _, _ = build_normalized_matrix(rows, V.THRESHOLDS, FACTOR_NAMES)
filled, _ = impute_missing(df)
X = filled[list(FACTOR_NAMES)].to_numpy()
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)


def oof(cw):
    t, p, c = [], [], []
    for tr, te in sgkf.split(X, labels, groups=groups):
        m = LogisticRegression(max_iter=1000, class_weight=cw).fit(X[tr], labels[tr])
        c.append(np.abs(m.coef_[0]))
        t.extend(labels[te])
        p.extend(m.predict_proba(X[te])[:, 1])
    return np.array(t), np.array(p), np.mean(c, axis=0)


def line(name, yt, yp, thr):
    pr = (yp >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pr).ravel()
    print("%-18s %.3f  %.3f  %.3f  %.3f  %2d %2d %2d %2d" % (
        name, precision_score(yt, pr, zero_division=0), recall_score(yt, pr),
        fbeta_score(yt, pr, beta=2.0), roc_auc_score(yt, yp), tp, fn, fp, tn))


hdr = "setting             prec   rec    F2    AUC   TP FN FP TN"
print("=== LEVER 1: lower threshold, plain weights (no refit) ===")
print(hdr)
yt, yp, _ = oof(None)
for thr in [0.50, 0.45, 0.40, 0.35, 0.30]:
    line("thr %.2f" % thr, yt, yp, thr)

print("\n=== LEVER 2: upweight POSITIVE class (refit), threshold 0.5 ===")
print(hdr)
for lbl, cw in [("pos x1.5", {0: 1.0, 1: 1.5}), ("pos x2", {0: 1.0, 1: 2.0}), ("pos x3", {0: 1.0, 1: 3.0})]:
    t, p, _ = oof(cw)
    line(lbl, t, p, 0.5)

print("\n=== LEVER 3: pos x2 refit + lower threshold ===")
print(hdr)
t2, p2, _ = oof({0: 1.0, 1: 2.0})
for thr in [0.50, 0.45, 0.40]:
    line("posx2 thr%.2f" % thr, t2, p2, thr)
