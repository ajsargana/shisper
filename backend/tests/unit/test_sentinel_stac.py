from unittest.mock import MagicMock

from app.ingestion.sentinel_stac import search_scenes


def _fake_client(monkeypatch, captured_calls: list):
    fake_search_result = MagicMock()
    fake_search_result.items.return_value = []

    fake_client = MagicMock()

    def fake_search(**kwargs):
        captured_calls.append(kwargs)
        return fake_search_result

    fake_client.search = fake_search

    monkeypatch.setattr("app.ingestion.sentinel_stac.Client.open", lambda url: fake_client)
    return fake_client


def test_search_scenes_omits_datetime_filter_by_default(monkeypatch):
    """Preserves the live path's existing 'most recent' behavior unchanged
    when no datetime_range is passed."""
    calls = []
    _fake_client(monkeypatch, calls)

    search_scenes("https://stac.example", (0, 0, 1, 1), ["sentinel-2-l2a"], max_cloud_cover=40)

    assert len(calls) == 1
    assert calls[0]["datetime"] is None


def test_search_scenes_forwards_datetime_range_for_historical_queries(monkeypatch):
    """This is what lets backtest.py query real historical Sentinel-2 scenes
    around an arbitrary past date instead of 'now'."""
    calls = []
    _fake_client(monkeypatch, calls)

    search_scenes(
        "https://stac.example", (0, 0, 1, 1), ["sentinel-2-l2a"], max_cloud_cover=40,
        datetime_range="2017-01-01/2017-02-15",
    )

    assert len(calls) == 1
    assert calls[0]["datetime"] == "2017-01-01/2017-02-15"
