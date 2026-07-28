"""Blanket rescale hurt healthy factors. Test SELECTIVE rescale: only the
genuinely dead ones, leaving working windows untouched."""
import json, sys
import numpy as np
sys.path.insert(0,"/srv/app")
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from scripts.landslide_training.feature_combination_search_v4_hma import THRESHOLDS
from scripts.landslide_training.fit_model import FACTOR_NAMES, build_normalized_matrix, impute_missing, spatial_block_ids

OUT="/srv/app/scripts/landslide_training/output"
rows=json.loads(open(f"{OUT}/kkh172_hma_rows_rain_on_snow.json").read())
y=np.array([r["label"] for r in rows])
groups=spatial_block_ids(np.array([r["lat"] for r in rows]),np.array([r["lon"] for r in rows]))
sgkf=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)

def rescale(names):
    T={f:dict(THRESHOLDS[f]) for f in FACTOR_NAMES}
    for f in names:
        raw=np.array([r.get(f) for r in rows if r.get(f) is not None],dtype=float)
        if len(raw)<20: continue
        lo,hi=np.percentile(raw,5),np.percentile(raw,95)
        if lo==hi: continue
        inv=THRESHOLDS[f]["low"]>THRESHOLDS[f]["high"]
        T[f]={"low":float(hi),"high":float(lo)} if inv else {"low":float(lo),"high":float(hi)}
    return T

def measure(T):
    df,_,_=build_normalized_matrix(rows,T,FACTOR_NAMES)
    X=impute_missing(df)[0][list(FACTOR_NAMES)].to_numpy()
    out={}
    for nm,mk in (("L2",lambda:LogisticRegression(max_iter=3000)),
                  ("GB",lambda:GradientBoostingClassifier(n_estimators=100,max_depth=2,learning_rate=0.08,random_state=42)),
                  ("RF",lambda:RandomForestClassifier(n_estimators=120,max_depth=5,min_samples_leaf=3,random_state=42))):
        p=np.zeros(len(y))
        for tr,te in sgkf.split(X,y,groups=groups):
            p[te]=mk().fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
        tn,fp,fn,tp=confusion_matrix(y,(p>=0.5).astype(int),labels=[0,1]).ravel()
        out[nm]=(roc_auc_score(y,p),fn,fp)
    return out

CONFIGS=[
 ("baseline (current)",[]),
 ("+roughness,relief",["terrain_roughness","relative_relief"]),
 ("+roughness,relief,deforest",["terrain_roughness","relative_relief","deforestation_history"]),
 ("+roughness,relief,twi",["terrain_roughness","relative_relief","twi"]),
 ("+roughness,relief,deforest,twi,seismic",["terrain_roughness","relative_relief","deforestation_history","twi","seismic_activity"]),
 ("ALL (previous test)",list(FACTOR_NAMES)),
]
print(f"{'config':<42} {'L2 AUC':>8} {'GB AUC':>8} {'RF AUC':>8}   {'RF FN/FP':>9}")
print("-"*82)
base=None
for label,names in CONFIGS:
    r=measure(rescale(names) if names else THRESHOLDS)
    if base is None: base=r
    mark=lambda k: "%+.4f"%(r[k][0]-base[k][0]) if names else "  base"
    print(f"{label:<42} {r['L2'][0]:>8.4f} {r['GB'][0]:>8.4f} {r['RF'][0]:>8.4f}   {str(r['RF'][1])+'/'+str(r['RF'][2]):>9}")
    if names:
        print(f"{'':<42} {mark('L2'):>8} {mark('GB'):>8} {mark('RF'):>8}")
