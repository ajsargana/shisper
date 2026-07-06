from app.plugins.glof_risk_engine.core import FactorInput, bucket_risk_level, compute_risk_score, normalize

CUTOFFS = {"low": 0, "moderate": 25, "elevated": 50, "high": 75, "critical": 90}


def test_normalize_clamps_to_0_1():
    assert normalize(-10, 0, 100) == 0.0
    assert normalize(150, 0, 100) == 1.0
    assert normalize(50, 0, 100) == 0.5


def test_bucket_risk_level():
    assert bucket_risk_level(0, CUTOFFS) == "low"
    assert bucket_risk_level(24.9, CUTOFFS) == "low"
    assert bucket_risk_level(25, CUTOFFS) == "moderate"
    assert bucket_risk_level(90, CUTOFFS) == "critical"
    assert bucket_risk_level(100, CUTOFFS) == "critical"


def test_compute_risk_score_all_factors_available():
    factors = [
        FactorInput("a", True, 100.0, weight=0.5, data_source="test", low=0, high=100),  # normalized 1.0
        FactorInput("b", True, 0.0, weight=0.5, data_source="test", low=0, high=100),  # normalized 0.0
    ]
    result = compute_risk_score(factors, CUTOFFS)
    assert result.overall_score == 50.0
    assert result.confidence_pct == 100.0
    assert result.risk_level == "elevated"  # cutoffs: elevated starts at 50


def test_compute_risk_score_rescales_over_available_factors_only():
    factors = [
        FactorInput("a", True, 100.0, weight=0.5, data_source="test", low=0, high=100),  # normalized 1.0
        FactorInput("stub_b", False, None, weight=0.5, data_source="stub"),
    ]
    result = compute_risk_score(factors, CUTOFFS)
    # Only "a" is available and fully normalized -> should score 100, not 50,
    # since the missing factor's weight is excluded from the denominator too.
    assert result.overall_score == 100.0
    assert result.confidence_pct == 50.0

    contributions = {c.name: c for c in result.contributions}
    assert contributions["stub_b"].available is False
    assert contributions["stub_b"].raw_value is None
    assert contributions["a"].weighted_contribution == 0.5


def test_compute_risk_score_no_factors_available():
    factors = [FactorInput("a", False, None, weight=1.0, data_source="stub")]
    result = compute_risk_score(factors, CUTOFFS)
    assert result.overall_score == 0.0
    assert result.confidence_pct == 0.0
    assert result.risk_level == "low"
