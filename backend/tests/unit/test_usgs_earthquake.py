import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest
import respx
from httpx import Response

from app.db.models.aoi import AOI
from app.db.models.seismic import SeismicAOIRelevance, SeismicEvent
from app.events import bus
from app.events.registry import clear_registry
from app.ingestion import usgs_earthquake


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
        config_snapshot={
            "lake_seed_point": {"lat": 36.5455, "lon": 74.0327},
            "data_sources": {"usgs_earthquake": {"search_radius_km": 150, "min_magnitude": 3.0}},
        },
    )


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    clear_registry()
    pool = AsyncMock()
    monkeypatch.setattr(bus, "get_arq_pool", AsyncMock(return_value=pool))
    yield
    clear_registry()


@pytest.mark.asyncio
@respx.mock
async def test_ingest_usgs_earthquakes_creates_events_and_relevance():
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    respx.get("https://earthquake.usgs.gov/fdsnws/event/1/query").mock(
        return_value=Response(
            200,
            json={
                "features": [
                    {
                        "id": "us700abcd",
                        "properties": {"mag": 4.3, "time": now_ms, "place": "Ghizer District region"},
                        "geometry": {"type": "Point", "coordinates": [74.1077, 36.5905, 10.0]},
                    }
                ]
            },
        )
    )

    session = FakeSession()
    aoi = _fake_aoi()
    result = await usgs_earthquake.ingest_usgs_earthquakes_for_aoi(session, aoi)

    assert result["new_events"] == 1
    assert result["total_features"] == 1
    assert sum(isinstance(o, SeismicEvent) for o in session.added) == 1
    assert sum(isinstance(o, SeismicAOIRelevance) for o in session.added) == 1

    relevance = next(o for o in session.added if isinstance(o, SeismicAOIRelevance))
    assert 0 < relevance.distance_km < 150


def test_distance_km_is_roughly_correct():
    # Roughly 1 degree of longitude at this latitude is ~89 km.
    d = usgs_earthquake._distance_km(36.5455, 74.0327, 36.5455, 75.0327)
    assert 80 < d < 95
