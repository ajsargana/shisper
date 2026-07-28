import json, numpy as np
from datetime import datetime, timezone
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
CW = {0: 1.0, 1: 2.0}  # upweight positives -> favor recall (fewer missed slides)

t, p, c, folds = [], [], [], []
for tr, te in sgkf.split(X, labels, groups=groups):
    m = LogisticRegression(max_iter=1000, class_weight=CW).fit(X[tr], labels[tr])
    c.append(np.abs(m.coef_[0]))
    yt, yp = labels[te], m.predict_proba(X[te])[:, 1]
    t.extend(yt); p.extend(yp)
    pr = (yp >= 0.5).astype(int)
    folds.append(dict(auc=float(roc_auc_score(yt, yp)) if len(set(yt)) > 1 else None,
                      recall=float(recall_score(yt, pr, zero_division=0)),
                      precision=float(precision_score(yt, pr, zero_division=0))))
yt, yp = np.array(t), np.array(p)
mc = np.mean(c, axis=0)
W = {FACTOR_NAMES[i]: float(mc[i] / mc.sum() * total_cur) for i in range(len(FACTOR_NAMES))}


def metrics_at(thr):
    pr = (yp >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pr).ravel()
    return dict(threshold=thr, precision=float(precision_score(yt, pr, zero_division=0)),
                recall=float(recall_score(yt, pr)), f2=float(fbeta_score(yt, pr, beta=2.0)),
                auc=float(roc_auc_score(yt, yp)), tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn))


report = dict(
    run="kkh172_hma_recall_classweight_pos2.0",
    generated_at=datetime.now(timezone.utc).isoformat(),
    method="LogisticRegression class_weight={0:1.0,1:2.0} (upweight positives -> reduce false negatives), "
           "5-fold StratifiedGroupKFold spatial blocks, HMA-8m rows n=172",
    operating_points={("thr_%.2f" % thr): metrics_at(thr) for thr in [0.50, 0.45, 0.40]},
    proposed_weights=W, current_weights=cur,
    banner="RECOMMENDATION ONLY -- recall-favoring (minimize missed slides). Not auto-applied to any live config.")
(OUT / "kkh172_hma_recall_weights.json").write_text(json.dumps(report, indent=2, default=str))
print("wrote kkh172_hma_recall_weights.json")
mp = report["operating_points"]
for k in ["thr_0.50", "thr_0.45", "thr_0.40"]:
    m = mp[k]
    print("  %s: recall=%.3f prec=%.3f F2=%.3f  FN=%d FP=%d" % (k, m["recall"], m["precision"], m["f2"], m["fn"], m["fp"]))
print("\n=== RECALL-FAVORING weights (pos x2) vs deployed ===")
print("factor                         recall_wt  deployed  delta")
for kf in sorted(FACTOR_NAMES, key=lambda k: -W[k]):
    print("  %-28s %6.3f   %6.3f  %+6.3f" % (kf, W[kf], cur.get(kf, 0.0), W[kf] - cur.get(kf, 0.0)))
