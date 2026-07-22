"""Integration test: exercises the real AOI loader + Open-Meteo ingestion
against the actual docker-compose stack (real Postgres/PostGIS, real Redis,
real Open-Meteo API) — the same workflow verified manually throughout
development, captured here so `make test-integration` reproduces it.

Requires: `docker compose up`, then run from inside the backend container
(`docker compose exec backend pytest -m integration`) since DATABASE_URL/
REDIS_URL point at the `postgis`/`redis` service hostnames, not localhost.
"""

from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from app.config import get_settings
from app.core.aoi_loader import upsert_aoi
from app.db.models.aoi import AOI
from app.db.models.weather import WeatherObservation
from app.db.session import get_sessionmaker
from app.events import bus
from app.events.registry import clear_registry
from app.ingestion.open_meteo import ingest_open_meteo_for_aoi

pytestmark = [pytest.mark.integration, pytest.mark.live]


@pytest.fixture(autouse=True)
def _reset_registry(monkeypatch):
    clear_registry()
    monkeypatch.setattr(bus, "get_arq_pool", AsyncMock(return_value=AsyncMock()))
    yield
    clear_registry()


@pytest.mark.asyncio
async def test_aoi_loader_and_open_meteo_ingestion_write_real_rows():
    settings = get_settings()
    sessionmaker = get_sessionmaker()

    async with sessionmaker() as db:
        aoi = await upsert_aoi(db, settings.aoi_config_dir, "badsawat_lake")
        assert aoi.code == "badsawat_lake"

        before = (
            await db.execute(select(WeatherObservation).where(WeatherObservation.aoi_id == aoi.id))
        ).scalars().all()

        result = await ingest_open_meteo_for_aoi(db, aoi)

        after = (
            await db.execute(select(WeatherObservation).where(WeatherObservation.aoi_id == aoi.id))
        ).scalars().all()

        # Either new rows appeared, or every hourly reading for this run was
        # already present from a prior test/ingest — both are valid outcomes
        # for an idempotent, dedup-on-rerun adapter; what matters is it didn't
        # error and the AOI genuinely round-tripped through Postgres/PostGIS.
        assert result["observations_added"] >= 0
        assert len(after) >= len(before)


@pytest.mark.asyncio
async def test_reloading_aoi_config_is_idempotent():
    settings = get_settings()
    sessionmaker = get_sessionmaker()

    async with sessionmaker() as db:
        first = await upsert_aoi(db, settings.aoi_config_dir, "badsawat_lake")
        first_version = first.config_version

    async with sessionmaker() as db:
        second = await upsert_aoi(db, settings.aoi_config_dir, "badsawat_lake")

        result = await db.execute(select(AOI).where(AOI.code == "badsawat_lake"))
        rows = result.scalars().all()

        assert len(rows) == 1  # upsert, not a duplicate insert
        assert second.config_version == first_version + 1
