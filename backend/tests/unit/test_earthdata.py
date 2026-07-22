import uuid
from datetime import datetime, timedelta, timezone

import pytest
import respx
from httpx import Response

from app.db.models.aoi import AOI
from app.db.models.scenes import SatelliteScene
from app.ingestion import earthdata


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
    from shapely.geometry import box
    from geoalchemy2.shape import from_shape

    return AOI(
        id=uuid.uuid4(),
        code="badsawat_lake",
        name="Badsawat Lake",
        boundary=from_shape(box(73.98, 36.51, 74.08, 36.58), srid=4326),
        config_snapshot={"data_sources": {"earthdata": {"collections": ["HLSL30"]}}},
    )


def test_footprint_from_polygons_parses_cmr_ring_format():
    entry = {"polygons": [["37.0 73.9 36.0 73.9 36.0 75.0 37.0 75.0 37.0 73.9"]]}
    geom = earthdata._footprint_from_polygons(entry)
    assert geom is not None
    assert geom.is_valid


def test_footprint_from_polygons_none_when_missing():
    assert earthdata._footprint_from_polygons({}) is None


@pytest.mark.asyncio
async def test_has_credentials_false_by_default(monkeypatch):
    from app.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("EARTHDATA_USERNAME", "")
    monkeypatch.setenv("EARTHDATA_PASSWORD", "")
    assert earthdata._has_credentials() is False
    get_settings.cache_clear()


@pytest.mark.asyncio
@respx.mock
async def test_ingest_earthdata_registers_granules_as_pending_credentials(monkeypatch):
    from app.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("EARTHDATA_USERNAME", "")
    monkeypatch.setenv("EARTHDATA_PASSWORD", "")

    respx.get(earthdata.CMR_GRANULES_URL).mock(
        return_value=Response(
            200,
            json={
                "feed": {
                    "entry": [
                        {
                            "id": "G12345-LPCLOUD",
                            "producer_granule_id": "HLS.L30.T43SDA.TEST",
                            "time_start": "2026-06-01T05:00:00.000Z",
                            "cloud_cover": "10",
                            "title": "HLS.L30.T43SDA.TEST",
                            "polygons": [["37.0 73.9 36.0 73.9 36.0 75.0 37.0 75.0 37.0 73.9"]],
                        }
                    ]
                }
            },
        )
    )

    session = FakeSession()
    aoi = _fake_aoi()
    since = datetime.now(timezone.utc) - timedelta(days=30)
    result = await earthdata.ingest_earthdata_for_aoi(session, aoi, since)

    assert result["new_scenes"] == 1
    assert result["credentials_configured"] is False
    scene = next(o for o in session.added if isinstance(o, SatelliteScene))
    assert scene.status == "pending_credentials"
    assert scene.source == "earthdata"
    get_settings.cache_clear()
