import uuid
from datetime import datetime, timedelta, timezone

import pytest
import respx
from httpx import Response

from app.db.models.aoi import AOI
from app.db.models.scenes import SatelliteScene
from app.ingestion import cdse_sentinel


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

    async def execute(self, _stmt):
        return FakeResult(None)


def _fake_aoi() -> AOI:
    from geoalchemy2.shape import from_shape
    from shapely.geometry import box

    return AOI(
        id=uuid.uuid4(),
        code="badsawat_lake",
        name="Badsawat Lake",
        boundary=from_shape(box(73.98, 36.51, 74.08, 36.58), srid=4326),
        config_snapshot={"data_sources": {"cdse_sentinel": {"collections": ["SENTINEL-2"]}}},
    )


@pytest.mark.asyncio
async def test_get_access_token_returns_none_without_credentials(monkeypatch):
    from app.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("CDSE_CLIENT_ID", "")
    monkeypatch.setenv("CDSE_CLIENT_SECRET", "")
    token = await cdse_sentinel.get_access_token()
    assert token is None
    get_settings.cache_clear()


@pytest.mark.asyncio
@respx.mock
async def test_get_access_token_fetches_when_credentials_present(monkeypatch):
    from app.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("CDSE_CLIENT_ID", "test-id")
    monkeypatch.setenv("CDSE_CLIENT_SECRET", "test-secret")
    respx.post(cdse_sentinel.TOKEN_URL).mock(return_value=Response(200, json={"access_token": "fake-token"}))

    token = await cdse_sentinel.get_access_token()
    assert token == "fake-token"

    get_settings.cache_clear()
    monkeypatch.setenv("CDSE_CLIENT_ID", "")
    monkeypatch.setenv("CDSE_CLIENT_SECRET", "")


@pytest.mark.asyncio
@respx.mock
async def test_ingest_cdse_registers_scenes_as_pending_credentials():
    respx.get(cdse_sentinel.CATALOG_URL).mock(
        return_value=Response(
            200,
            json={
                "value": [
                    {
                        "Id": "abc-123",
                        "Name": "S2B_TEST.SAFE",
                        "ContentDate": {"Start": "2026-06-01T05:00:00.000000Z"},
                        "GeoFootprint": {
                            "type": "Polygon",
                            "coordinates": [[[74.5, 36.3], [74.7, 36.3], [74.7, 36.4], [74.5, 36.4], [74.5, 36.3]]],
                        },
                    }
                ]
            },
        )
    )

    session = FakeSession()
    aoi = _fake_aoi()
    since = datetime.now(timezone.utc) - timedelta(days=30)
    result = await cdse_sentinel.ingest_cdse_for_aoi(session, aoi, since)

    assert result["new_scenes"] == 1
    assert result["credentials_configured"] is False
    scene = next(o for o in session.added if isinstance(o, SatelliteScene))
    assert scene.status == "pending_credentials"
    assert scene.source == "cdse"
