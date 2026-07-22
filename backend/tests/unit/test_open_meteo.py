import uuid
from datetime import datetime, timedelta, timezone

import pytest
import respx
from httpx import Response

from app.db.models.aoi import AOI
from app.db.models.weather import WeatherForecast, WeatherObservation
from app.events import bus
from app.events.registry import clear_registry
from app.ingestion import open_meteo


class FakeResult:
    def __init__(self, value=None):
        self._value = value

    def scalar_one_or_none(self):
        return self._value


class FakeSession:
    def __init__(self):
        self.added: list = []

    def add(self, obj):
        if getattr(obj, "id", None) is None:
            obj.id = uuid.uuid4()
        self.added.append(obj)

    async def commit(self):
        pass

    async def flush(self):
        pass

    async def refresh(self, obj):
        pass

    async def execute(self, _stmt):
        return FakeResult(None)


def _fake_aoi() -> AOI:
    return AOI(
        id=uuid.uuid4(),
        code="badsawat_lake",
        name="Badsawat Lake",
        config_snapshot={"lake_seed_point": {"lat": 36.5455, "lon": 74.0327}},
    )


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    clear_registry()
    monkeypatch.setattr(bus, "get_arq_pool", _async_mock_pool())
    yield
    clear_registry()


def _async_mock_pool():
    from unittest.mock import AsyncMock

    pool = AsyncMock()
    return AsyncMock(return_value=pool)


@pytest.mark.asyncio
@respx.mock
async def test_ingest_open_meteo_splits_observations_and_forecasts():
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    times = [(now + timedelta(hours=offset)).strftime("%Y-%m-%dT%H:%M") for offset in (-2, -1, 1, 2)]
    n = len(times)

    respx.get("https://api.open-meteo.com/v1/forecast").mock(
        return_value=Response(
            200,
            json={
                "timezone": "UTC",
                "hourly": {
                    "time": times,
                    "temperature_2m": [1.0] * n,
                    "precipitation": [0.1] * n,
                    "rain": [0.1] * n,
                    "snowfall": [0.0] * n,
                    "relative_humidity_2m": [80] * n,
                    "wind_speed_10m": [2.0] * n,
                    "shortwave_radiation": [0.0] * n,
                },
            },
        )
    )

    session = FakeSession()
    aoi = _fake_aoi()
    result = await open_meteo.ingest_open_meteo_for_aoi(session, aoi)

    assert result["observations_added"] == 2
    assert result["forecasts_added"] == 2
    assert sum(isinstance(o, WeatherObservation) for o in session.added) == 2
    assert sum(isinstance(o, WeatherForecast) for o in session.added) == 2
