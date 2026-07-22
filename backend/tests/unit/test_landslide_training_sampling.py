import random
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from scripts.landslide_training import sampling
from scripts.landslide_training.sampling import SamplePoint, expand_bbox_km, generate_negative_samples, haversine_km

BBOX = (72.5, 34.8, 73.6, 35.8)


def _positive(lat: float, lon: float, date: datetime) -> SamplePoint:
    return SamplePoint(point_id=f"coolr_{lat}_{lon}", lat=lat, lon=lon, label=1, reference_date=date, source="coolr")


def test_expand_bbox_km_widens_in_every_direction():
    original = (72.5, 34.8, 73.6, 35.8)
    widened = expand_bbox_km(original, 50.0)
    assert widened[0] < original[0]
    assert widened[1] < original[1]
    assert widened[2] > original[2]
    assert widened[3] > original[3]


def test_haversine_km_zero_for_same_point():
    assert haversine_km(35.0, 73.0, 35.0, 73.0) == pytest.approx(0.0, abs=1e-9)


def test_haversine_km_matches_known_distance():
    # ~1 degree of latitude is ~111km.
    assert haversine_km(35.0, 73.0, 36.0, 73.0) == pytest.approx(111.0, rel=0.01)


def test_generate_negatives_respects_exclusion_radius():
    positives = [
        _positive(35.30, 73.00, datetime(2015, 3, 1, tzinfo=timezone.utc)),
        _positive(35.35, 73.10, datetime(2018, 7, 15, tzinfo=timezone.utc)),
    ]
    negatives = generate_negative_samples(positives, BBOX, count=15, exclusion_km=2.0, rng=random.Random(7))
    for neg in negatives:
        for pos in positives:
            assert haversine_km(neg.lat, neg.lon, pos.lat, pos.lon) >= 2.0


def test_generate_negatives_returns_requested_count():
    positives = [_positive(35.30, 73.00, datetime(2015, 3, 1, tzinfo=timezone.utc))]
    negatives = generate_negative_samples(positives, BBOX, count=8, exclusion_km=1.0, rng=random.Random(1))
    assert len(negatives) == 8
    assert all(n.label == 0 for n in negatives)
    assert all(n.source == "generated_pseudo_absence" for n in negatives)


def test_generate_negatives_reference_dates_drawn_from_positive_range():
    positives = [
        _positive(35.30, 73.00, datetime(2010, 1, 1, tzinfo=timezone.utc)),
        _positive(35.35, 73.10, datetime(2020, 1, 1, tzinfo=timezone.utc)),
    ]
    negatives = generate_negative_samples(positives, BBOX, count=20, exclusion_km=1.0, rng=random.Random(3))
    for neg in negatives:
        assert datetime(2010, 1, 1, tzinfo=timezone.utc) <= neg.reference_date <= datetime(2020, 1, 1, tzinfo=timezone.utc)


def test_generate_negatives_raises_when_no_positive_has_a_date():
    undated = [SamplePoint("coolr_x", 35.0, 73.0, 1, None, "coolr")]
    with pytest.raises(ValueError):
        generate_negative_samples(undated, BBOX, count=5)


def test_generate_negatives_raises_when_bbox_too_small_for_count():
    positives = [_positive(35.30, 73.00, datetime(2015, 3, 1, tzinfo=timezone.utc))]
    tiny_bbox = (72.999, 35.299, 73.001, 35.301)  # a few hundred metres across
    with pytest.raises(ValueError):
        generate_negative_samples(positives, tiny_bbox, count=100, exclusion_km=1.0, rng=random.Random(1))


# ---- fetch_positive_samples_from_db -----------------------------------------

async def test_fetch_positive_samples_from_db_skips_undated_events(monkeypatch):
    dated = SimpleNamespace(
        event_date=datetime(2017, 2, 12, tzinfo=timezone.utc), source_event_id="123", geom="geom-dated",
    )
    undated = SimpleNamespace(event_date=None, source_event_id="456", geom="geom-undated")

    db = AsyncMock()
    db.execute.return_value = SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: [dated, undated]))
    monkeypatch.setattr(sampling, "to_shape", lambda geom: SimpleNamespace(x=73.2, y=35.3))

    points = await sampling.fetch_positive_samples_from_db(db, corridor=SimpleNamespace(id="corridor-1"))

    assert len(points) == 1
    assert points[0].point_id == "coolr_123"
    assert points[0].label == 1
    assert points[0].source == "coolr_db_cached"
    assert points[0].lat == pytest.approx(35.3)
    assert points[0].lon == pytest.approx(73.2)
