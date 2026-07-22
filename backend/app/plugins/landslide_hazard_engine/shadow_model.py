"""Shadow Gradient Boosting landslide-hazard score -- a real, disclosed
second opinion alongside the primary L2-logistic `overall_score`, not a
replacement for it (see DATASET_README.md's "Investigated: Random Forest /
Gradient Boosting" section for why L2 stays the live decision-making score:
auditability, a direct per-factor weight vector a tree ensemble doesn't
give without added SHAP machinery). The shadow score exists because the
exhaustive v3 combination search found GB decisively more *confident* on
individual calls than L2 (9% ambiguous vs 27-33% for L2's best set, see
DATASET_README.md's "Exhaustive combination search (v3)" section) -- worth
surfacing small on the front-end for comparison, not worth trusting for
alerting at n=157.

The persisted artifact (`shadow_model/gb_shadow_model.joblib`, built by
`scripts/landslide_training/train_shadow_gb_model.py`) is self-contained:
its own normalization thresholds, DEM-cluster PCA transform, and
imputation medians, all frozen at training time -- this module never reads
`landslide_hazard_thresholds` from the live corridor config. That's
deliberate: a later change to the live corridor's thresholds (recalibrating
the L2 score) must NOT silently change what this frozen GB model was
actually trained and cross-validated against. Retraining (a new joblib
artifact) is the only way this score changes."""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

ARTIFACT_PATH = Path(__file__).parent / "shadow_model" / "gb_shadow_model.joblib"

# A GB prediction built almost entirely from imputed training medians isn't
# a real read on this specific segment -- it's mostly the model's prior.
# Requires at least half of the 11 features to be real, disclosed
# observations before returning a score at all, same "unavailable != a
# silent default" posture as the primary score's `confidence_pct`.
MIN_AVAILABLE_FRACTION = 0.5


@dataclass
class ShadowScoreResult:
    score: float | None  # 0-100; None if too few real factors were available to trust a call (see MIN_AVAILABLE_FRACTION)
    n_available: int
    n_total: int
    available_factors: list[str] = field(default_factory=list)
    imputed_factors: list[str] = field(default_factory=list)
    source: str = ""


@lru_cache(maxsize=1)
def _load_artifact() -> dict:
    """Cached for the process lifetime -- the artifact is only ever
    replaced by re-running `train_shadow_gb_model.py` and restarting the
    service, never mutated in place, so a stale in-memory copy for the
    process's lifetime is the correct behavior, not a bug."""
    return joblib.load(ARTIFACT_PATH)


def _normalize(raw_value: float, low: float, high: float) -> float:
    """Same linear normalization as `glof_risk_engine.core.normalize`,
    reimplemented rather than imported so this module's only external
    dependency is the frozen artifact -- not the live L2 engine's module,
    which is a separate (if currently identical) piece of scoring logic."""
    if high == low:
        return 0.0
    score = (raw_value - low) / (high - low)
    return max(0.0, min(1.0, score))


def compute_shadow_score(real_values: dict[str, tuple[float | None, object]]) -> ShadowScoreResult:
    """`real_values` is the same {factor_name: (raw_value, as_of)} dict
    `gather_factors()` already builds for the primary L2 score -- reused
    directly rather than re-fetched, so this never issues a second round of
    DB/raster/API calls for data the caller already gathered.

    Raises whatever `joblib.load` raises (e.g. `FileNotFoundError`) if the
    artifact hasn't been built yet -- callers should treat that as "shadow
    score not available yet", not let it fail the primary L2 assessment
    (see `service.py`'s call site)."""
    artifact = _load_artifact()
    thresholds = artifact["thresholds"]

    dem_normalized: dict[str, float | None] = {}
    for name in artifact["dem_cluster"]:
        raw = real_values.get(name, (None, None))[0]
        dem_normalized[name] = (
            _normalize(float(raw), thresholds[name]["low"], thresholds[name]["high"]) if raw is not None else None
        )
    dem_available = any(v is not None for v in dem_normalized.values())
    dem_row = np.array([
        dem_normalized[name] if dem_normalized[name] is not None else artifact["dem_medians"][name]
        for name in artifact["dem_cluster"]
    ])
    centered = dem_row - np.array(artifact["dem_pca_mean"])
    raw_component = float(np.dot(centered, np.array(artifact["dem_pca_components"])))
    signed_component = artifact["dem_pca_sign"] * raw_component
    comp_min, comp_max = artifact["dem_composite_min"], artifact["dem_composite_max"]
    dem_composite = (signed_component - comp_min) / (comp_max - comp_min) if comp_max > comp_min else 0.5
    dem_composite = max(0.0, min(1.0, dem_composite))

    available_factors: list[str] = []
    imputed_factors: list[str] = []
    feature_values: dict[str, float] = {}
    for name in artifact["fixed_factors"] + artifact["optional_factors"]:
        raw = real_values.get(name, (None, None))[0]
        if raw is not None:
            feature_values[name] = _normalize(float(raw), thresholds[name]["low"], thresholds[name]["high"])
            available_factors.append(name)
        else:
            feature_values[name] = artifact["factor_medians"][name]
            imputed_factors.append(name)
    feature_values["dem_composite"] = dem_composite
    (available_factors if dem_available else imputed_factors).append("dem_composite")

    n_total = len(artifact["feature_order"])
    n_available = len(available_factors)
    if n_available / n_total < MIN_AVAILABLE_FRACTION:
        return ShadowScoreResult(
            score=None, n_available=n_available, n_total=n_total,
            available_factors=available_factors, imputed_factors=imputed_factors,
            source=artifact["source"],
        )

    X = np.array([[feature_values[name] for name in artifact["feature_order"]]])
    proba = float(artifact["model"].predict_proba(X)[0, 1])
    return ShadowScoreResult(
        score=100.0 * proba, n_available=n_available, n_total=n_total,
        available_factors=available_factors, imputed_factors=imputed_factors,
        source=artifact["source"],
    )
