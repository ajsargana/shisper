from datetime import datetime, timezone

from app.ingestion.historical_landslides import parse_epoch_ms, parse_location_accuracy_km


def test_parse_location_accuracy_km_parses_km_suffix():
    assert parse_location_accuracy_km("5km") == 5.0
    assert parse_location_accuracy_km("25km") == 25.0
    assert parse_location_accuracy_km("0.5km") == 0.5


def test_parse_location_accuracy_km_case_insensitive():
    assert parse_location_accuracy_km("10KM") == 10.0


def test_parse_location_accuracy_km_unknown_or_missing_returns_none():
    assert parse_location_accuracy_km("unknown") is None
    assert parse_location_accuracy_km(None) is None
    assert parse_location_accuracy_km("") is None


def test_parse_epoch_ms_converts_to_utc_datetime():
    # 2013-01-12T00:00:00Z in epoch milliseconds (real COOLR event_id 4709's date).
    result = parse_epoch_ms(1357948800000)
    assert result == datetime(2013, 1, 12, tzinfo=timezone.utc)


def test_parse_epoch_ms_none_stays_none():
    assert parse_epoch_ms(None) is None
