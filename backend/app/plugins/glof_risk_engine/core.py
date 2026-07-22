"""GLOF risk scoring: a heuristic weighted combination of normalized hazard
factors, not a physically-calibrated hydrological/geotechnical model — that
would need historical GLOF event data for this specific lake to fit against,
which doesn't exist. What this *does* give honestly: every factor's raw
value, normalization, weight, and contribution is stored
(risk_factor_contributions), and `confidence_pct` tells you what fraction of
the model is actually instrumented vs stub-backed, so "62/100 risk" always
comes with "on 55% of the intended factors" rather than pretending
completeness."""

from dataclasses import dataclass
from datetime import datetime


@dataclass
class FactorInput:
    name: str
    available: bool
    raw_value: float | None
    weight: float
    data_source: str
    low: float = 0.0
    high: float = 1.0
    notes: str | None = None
    # Timestamp of the underlying observation/measurement this factor's
    # raw_value was read from -- None for factors that are themselves live
    # aggregates over a rolling window (e.g. 30-day seismic decay) or static
    # reference layers (e.g. fault distance), where a single "as of" instant
    # isn't a meaningful concept, rather than unavailable data.
    as_of: datetime | None = None


@dataclass
class FactorContribution:
    name: str
    available: bool
    raw_value: float | None
    normalized_score: float | None
    weight: float
    weighted_contribution: float | None
    data_source: str
    notes: str | None
    as_of: datetime | None = None


@dataclass
class RiskResult:
    overall_score: float
    confidence_pct: float
    risk_level: str
    contributions: list[FactorContribution]


def normalize(raw_value: float, low: float, high: float) -> float:
    """Linear normalization to [0, 1]; raw_value at/beyond `high` -> 1.0,
    at/below `low` -> 0.0. Handles low > high (an inverted factor, e.g. one
    where a *smaller* raw value is riskier) by flipping the same way."""
    if high == low:
        return 0.0
    score = (raw_value - low) / (high - low)
    return max(0.0, min(1.0, score))


def bucket_risk_level(score: float, cutoffs: dict[str, float]) -> str:
    """`cutoffs` maps level name -> minimum score for that level, e.g.
    {"low": 0, "moderate": 25, "elevated": 50, "high": 75, "critical": 90}."""
    ordered = sorted(cutoffs.items(), key=lambda kv: kv[1], reverse=True)
    for level, threshold in ordered:
        if score >= threshold:
            return level
    return ordered[-1][0]


def compute_risk_score(factors: list[FactorInput], risk_level_cutoffs: dict[str, float]) -> RiskResult:
    contributions = []
    weighted_sum = 0.0
    available_weight = 0.0
    total_weight = sum(f.weight for f in factors)

    for f in factors:
        if f.available and f.raw_value is not None:
            normalized = normalize(f.raw_value, f.low, f.high)
            weighted = f.weight * normalized
            weighted_sum += weighted
            available_weight += f.weight
            contributions.append(
                FactorContribution(
                    f.name, True, f.raw_value, normalized, f.weight, weighted, f.data_source, f.notes, f.as_of
                )
            )
        else:
            contributions.append(
                FactorContribution(f.name, False, None, None, f.weight, None, f.data_source, f.notes, f.as_of)
            )

    overall_score = 100.0 * weighted_sum / available_weight if available_weight > 0 else 0.0
    confidence_pct = 100.0 * available_weight / total_weight if total_weight > 0 else 0.0
    risk_level = bucket_risk_level(overall_score, risk_level_cutoffs)

    return RiskResult(overall_score, confidence_pct, risk_level, contributions)
