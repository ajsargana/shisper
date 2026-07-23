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
    def __init__(self, value=None, rows=None):
        self._value = value
        self._rows = rows or []

    def scalar_one_or_none(self):
        return self._value

    def fetchall(self):
        return self._rows


# Maps the target table of a bulk `pg_insert(...)` back to its mapped class so
# FakeSession can reconstruct the rows the persistence layer upserts. The
# production code moved from per-row `db.add()` to a single atomic bulk upsert
# (see _persist_open_meteo's docstring), so the fake session models that path
# rather than the old add()-per-row one.
_TABLE_TO_MODEL = {
    WeatherObservation.__tablename__: WeatherObservation,
    WeatherForecast.__tablename__: WeatherForecast,
}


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

    async def execute(self, stmt):
        # Bulk upsert path: reconstruct one model instance per values() dict so
        # the `session.added` assertions still see what was persisted, and
        # return a FakeResult whose fetchall() has one row per insert (the
        # RETURNING id count the caller uses for observations/forecasts_added).
        if getattr(stmt, "is_insert", False):
            model = _TABLE_TO_MODEL[stmt.table.name]
            value_dicts = stmt._multi_values[0]
            rows = []
            for value_dict in value_dicts:
                kwargs = {col.name: val for col, val in value_dict.items()}
                self.add(model(**kwargs))
                rows.append((uuid.uuid4(),))
            return FakeResult(rows=rows)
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
