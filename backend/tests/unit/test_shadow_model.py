from unittest.mock import AsyncMock

import pytest

from app.plugins.landslide_hazard_engine import service as svc
from app.plugins.landslide_hazard_engine import shadow_model as sm


def _artifact():
    return sm._load_artifact()


def _midpoint_real_values() -> dict[str, tuple[float, None]]:
    """One real value per factor the persisted artifact actually uses (base
    5 + DEM cluster + the 5 optional factors from the v3 combination
    search's GB pick), each at its threshold band's midpoint -- a real,
    in-range value for every factor, not an edge case."""
    artifact = _artifact()
    names = artifact["fixed_factors"] + artifact["optional_factors"] + artifact["dem_cluster"]
    values = {}
    for name in names:
        t = artifact["thresholds"][name]
        values[name] = ((t["low"] + t["high"]) / 2.0, None)
    return values


def test_load_artifact_is_cached():
    assert sm._load_artifact() is sm._load_artifact()


def test_full_availability_yields_a_bounded_score():
    result = sm.compute_shadow_score(_midpoint_real_values())
    assert result.score is not None
    assert 0.0 <= result.score <= 100.0
    assert result.n_available == result.n_total
    assert result.imputed_factors == []


def test_mostly_missing_factors_returns_none_not_a_fabricated_score():
    artifact = _artifact()
    only_one = artifact["fixed_factors"][0]
    t = artifact["thresholds"][only_one]
    sparse_values = {only_one: ((t["low"] + t["high"]) / 2.0, None)}

    result = sm.compute_shadow_score(sparse_values)

    assert result.score is None
    assert result.n_available < result.n_total * sm.MIN_AVAILABLE_FRACTION


def test_partial_dem_cluster_still_counts_dem_composite_as_available():
    artifact = _artifact()
    values = _midpoint_real_values()
    # Blank out all but one DEM-cluster factor -- dem_composite should still
    # be treated as a real (if partially imputed) observation, not fully
    # missing, since at least one real terrain reading fed the PCA input.
    for name in artifact["dem_cluster"][1:]:
        values[name] = (None, None)

    result = sm.compute_shadow_score(values)

    assert "dem_composite" in result.available_factors
    assert result.score is not None


def test_fully_missing_dem_cluster_marks_dem_composite_imputed():
    artifact = _artifact()
    values = _midpoint_real_values()
    for name in artifact["dem_cluster"]:
        values[name] = (None, None)

    result = sm.compute_shadow_score(values)

    assert "dem_composite" in result.imputed_factors
    assert "dem_composite" not in result.available_factors


def test_unknown_factor_names_in_real_values_are_ignored():
    """`real_values` passed in by `service.py` carries every one of the live
    engine's 21 factors (via `FactorInput`), not just the 11 this shadow
    model actually uses -- extras (e.g. road_proximity_km, twi as a
    standalone key) must be silently ignored, not raise."""
    values = _midpoint_real_values()
    values["road_proximity_km"] = (1.5, None)
    values["not_a_real_factor_at_all"] = (999.0, None)

    result = sm.compute_shadow_score(values)

    assert result.score is not None


def test_shadow_gb_score_wrapper_returns_none_on_artifact_failure(monkeypatch):
    """`service._shadow_gb_score` must never let a shadow-model failure
    (missing artifact, bad input, anything) fail the primary L2 assessment
    -- see its own docstring."""
    def _raise(_real_values):
        raise FileNotFoundError("artifact not built yet")

    monkeypatch.setattr(svc, "compute_shadow_score", _raise)
    factors = [
        svc.FactorInput(name="rainfall_7d", available=True, raw_value=10.0, weight=0.2, data_source="computed"),
    ]

    assert svc._shadow_gb_score(factors) is None


def test_shadow_gb_score_wrapper_reuses_gathered_factor_values(monkeypatch):
    """No second DB/raster/API round-trip -- `_shadow_gb_score` must build
    its input purely from the already-gathered `FactorInput` list."""
    captured = {}

    def _capture(real_values):
        captured.update(real_values)
        return sm.ShadowScoreResult(score=42.0, n_available=1, n_total=1)

    monkeypatch.setattr(svc, "compute_shadow_score", _capture)
    factors = [
        svc.FactorInput(name="rainfall_7d", available=True, raw_value=10.0, weight=0.2, data_source="computed"),
        svc.FactorInput(name="soil_moisture", available=False, raw_value=None, weight=0.1, data_source="computed"),
    ]

    score = svc._shadow_gb_score(factors)

    assert score == 42.0
    assert captured["rainfall_7d"][0] == 10.0
    assert captured["soil_moisture"][0] is None
