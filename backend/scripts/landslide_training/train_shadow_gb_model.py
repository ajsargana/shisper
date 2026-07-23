#!/usr/bin/env python
"""Fits and persists the shadow Gradient Boosting model -- the artifact
`landslide_hazard_engine/shadow_model.py` loads at live inference time.

Factor set is `feature_combination_search.py` v3's GB "balanced" pick (best
AUC among the sets with single-digit ambiguous%, not just best AUC outright
-- see DATASET_README.md's "Exhaustive combination search (v3)" section). The
factor set is unchanged; the GB *hyperparameters* were subsequently retuned
(2026-07-19) from the search's n100/depth-2/lr.08 to depth-1 additive stumps
(n600/depth-1/lr.02/subsample-.5) to fix a live-observed rainfall knife-edge:
the search-tuned model jumped a median of ~25 (max ~52) hazard points per 2mm
of rainfall across the 157 real segment backgrounds, because a depth-2 GB
concentrates sharp joint splits on rainfall (its single strongest factor at
~0.32 importance). Depth-1 stumps make each tree's per-split logit small, more
than halving that worst-case jump (to ~11 median / ~21.5 max per 2mm). The
tradeoff is disclosed and real -- confidence drops (the sharp decision
boundary and the low ambiguous% are the same property), so CV moves from
AUC=0.947/recall=0.870/ambiguous%=8.9 to AUC=0.944/recall=0.856/ambiguous%=14
(see CV_METRICS below, recomputed for these exact hyperparameters). Rainfall
renormalization was ruled out first: GB is invariant to monotonic feature
transforms, so rescaling rainfall leaves predictions bit-identical (verified).

    base 5 (toe_erosion_proxy, rainfall_7d, historical_landslide_density,
    seismic_activity, distance_to_fault_km)
  + dem_composite (PCA(1) over slope/curvature/terrain_roughness/
    relative_relief/twi -- same collapse as the combination search, see its
    own docstring for why: 2^21 combinations is intractable, and the 5 DEM
    factors are severely collinear anyway)
  + drainage_density, insar_deformation, monthly_rainfall_anomaly,
    slope_stability_factor, vegetation_loss

The CV metrics above are the honest performance estimate -- this script
does NOT hold out a further test split for the persisted model. Once a
factor set has been validated by CV elsewhere (the combination search), the
deployed artifact is refit on all 157 available points, standard practice
for a small-n model where held-out rows would otherwise permanently forfeit
real signal for no additional validation benefit (the CV already answered
"does this generalize").

Persists a single joblib dict (model + PCA transform + imputation medians +
the exact feature order + normalization thresholds used at training time)
to `landslide_hazard_engine/shadow_model/gb_shadow_model.joblib` -- self-
contained on purpose, so a later change to the live corridor config's
`landslide_hazard_thresholds` doesn't silently change what this frozen
model was actually trained against (see `shadow_model.py`'s docstring).

Run via `docker compose exec -T backend python
scripts/landslide_training/train_shadow_gb_model.py`"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import joblib
import numpy as np
import yaml
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier

from scripts.landslide_training.fit_model import build_normalized_matrix, impute_missing

ROWS_PATH = Path(__file__).parent / "output" / "kkh172patch2_rows_slope_stability_toe_erosion_soilmoisture_rain_on_snow.json"
CORRIDOR_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "corridors" / "thakot_dasu_kkh.yaml"
OUT_DIR = Path(__file__).resolve().parents[2] / "app" / "plugins" / "landslide_hazard_engine" / "shadow_model"
OUT_PATH = OUT_DIR / "gb_shadow_model.joblib"

DEM_CLUSTER = ("slope", "curvature", "terrain_roughness", "relative_relief", "twi")
# Factor set selected 2026-07-23 as the best all-around Gradient Boosting
# combination in the exhaustive v4 search (feature_combination_search_v4.jsonl):
# the highest-AUC combo that ALSO maximises recall and minimises ambiguity
# (search hyperparams: AUC 0.945, recall 0.883, ambiguous 8.9%), and the
# parsimonious n=11 variant that drops the mostly-null insar_deformation for
# the same metrics. dem_composite (the 5 DEM factors via PCA) is the 12th
# feature. Includes rain_on_snow_score -- now a real weighted factor in the
# main L2 engine too, so the shadow's second opinion sees the same signal.
FIXED_FACTORS = ("toe_erosion_proxy", "rainfall_7d", "historical_landslide_density", "seismic_activity", "distance_to_fault_km")
OPTIONAL_FACTORS = ("drainage_density", "monthly_rainfall_anomaly", "rain_on_snow_score", "soil_moisture", "slope_stability_factor")
ALL_FACTORS = FIXED_FACTORS + OPTIONAL_FACTORS
FEATURE_ORDER = FIXED_FACTORS + ("dem_composite",) + tuple(sorted(OPTIONAL_FACTORS))

# n600/depth-2/lr.02/subsample.5, retuned 2026-07-23 for the v4 best-all-around
# feature set. Keeps the smooth ensemble the old depth-1 config was chosen for
# (600 trees + low lr .02 + subsample .5 = many small, diverse contributions,
# no rainfall knife-edge) but restores depth-2 so pairwise interactions are
# available -- with the new, less rainfall-dominated factor set (rain_on_snow,
# soil_moisture in the mix) that lifts CV AUC 0.928->0.940 and recall
# 0.843->0.868 while DROPPING ambiguity 10.2%->5.7% vs the depth-1 version, and
# stays smoother than the search's own n100/depth-2/lr.08 (5.7% vs 8.9%
# ambiguous). Measured in-script via _cv_metrics.
GB_PARAMS = dict(n_estimators=600, max_depth=2, learning_rate=0.02, subsample=0.5, random_state=42)

def _cv_metrics(X: np.ndarray, labels: np.ndarray, lats: np.ndarray, lons: np.ndarray) -> dict:
    """5-fold spatially-blocked CV (StratifiedGroupKFold, 20km blocks, pooled
    out-of-fold proba), the same protocol the combination search used --
    measured live for THIS feature set + GB_PARAMS rather than a stale
    hardcode, so the artifact's self-reported metrics always match the model
    actually shipped."""
    from sklearn.metrics import recall_score, roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    from scripts.landslide_training.fit_model import spatial_block_ids

    groups = spatial_block_ids(lats, lons)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    all_true, all_proba, recalls = [], [], []
    for tr, te in sgkf.split(X, labels, groups=groups):
        m = GradientBoostingClassifier(**GB_PARAMS)
        m.fit(X[tr], labels[tr])
        all_true.extend(labels[te])
        all_proba.extend(m.predict_proba(X[te])[:, 1])
        recalls.append(recall_score(labels[te], m.predict(X[te]), zero_division=0))
    at, ap = np.array(all_true), np.array(all_proba) * 100
    auc = float(roc_auc_score(at, ap)) if len(np.unique(at)) > 1 else None
    return {
        "auc": auc, "recall": float(np.mean(recalls)),
        "ambiguous_pct": float(100.0 * np.sum((ap > 35) & (ap < 65)) / len(ap)),
    }


def main() -> None:
    rows = json.loads(ROWS_PATH.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(CORRIDOR_CONFIG_PATH.read_text(encoding="utf-8"))
    thresholds = {name: dict(cfg["landslide_hazard_thresholds"][name]) for name in ALL_FACTORS + DEM_CLUSTER}

    labels = np.array([r["label"] for r in rows])

    dem_df, _, _ = build_normalized_matrix(rows, thresholds, DEM_CLUSTER)
    dem_filled, dem_medians = impute_missing(dem_df)
    dem_X = dem_filled[list(DEM_CLUSTER)].to_numpy()
    pca = PCA(n_components=1, random_state=42)
    raw_component = pca.fit_transform(dem_X).ravel()
    sign = 1.0 if np.corrcoef(raw_component, labels)[0, 1] >= 0 else -1.0
    signed_component = sign * raw_component
    comp_min, comp_max = float(signed_component.min()), float(signed_component.max())
    dem_composite = (signed_component - comp_min) / (comp_max - comp_min)

    factor_df, _, availability_pct = build_normalized_matrix(rows, thresholds, ALL_FACTORS)
    factor_filled, factor_medians = impute_missing(factor_df)

    X_cols = [factor_filled[name].to_numpy() for name in FIXED_FACTORS]
    X_cols.append(dem_composite)
    X_cols += [factor_filled[name].to_numpy() for name in sorted(OPTIONAL_FACTORS)]
    X = np.column_stack(X_cols)
    assert X.shape[1] == len(FEATURE_ORDER)

    cv_metrics = _cv_metrics(
        X, labels,
        np.array([r["lat"] for r in rows]), np.array([r["lon"] for r in rows]),
    )

    model = GradientBoostingClassifier(**GB_PARAMS)
    model.fit(X, labels)

    artifact = {
        "model": model,
        "feature_order": FEATURE_ORDER,
        "fixed_factors": FIXED_FACTORS,
        "optional_factors": OPTIONAL_FACTORS,
        "dem_cluster": DEM_CLUSTER,
        "dem_medians": dem_medians,
        "dem_pca_components": pca.components_[0].tolist(),
        "dem_pca_mean": pca.mean_.tolist(),
        "dem_pca_sign": sign,
        "dem_composite_min": comp_min,
        "dem_composite_max": comp_max,
        "factor_medians": factor_medians,
        "thresholds": thresholds,
        "availability_pct": availability_pct,
        "cv_metrics": cv_metrics,
        "n_training_samples": len(rows),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "source": "kkh172patch2 rows + rain_on_snow_score; v4 search best all-around GB set (n=11, AUC/recall-max + ambiguity-min); GB n600/depth1 smooth",
        "gb_params": GB_PARAMS,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, OUT_PATH)
    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    print(f"trained on {len(rows)} points, {int(labels.sum())} positive / {int((1 - labels).sum())} negative")
    print(f"dem_composite PCA explained_variance_ratio={pca.explained_variance_ratio_[0]:.3f}")
    print(f"feature order: {FEATURE_ORDER}")
    print(f"CV metrics (5-fold spatially-blocked, measured for this feature set + GB_PARAMS): {cv_metrics}")


if __name__ == "__main__":
    main()
