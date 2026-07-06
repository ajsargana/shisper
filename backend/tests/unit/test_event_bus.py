import uuid
from unittest.mock import AsyncMock

import pytest

from app.events import bus
from app.events.registry import clear_registry, on_event
from app.events.types import EventPayload, EventType


@pytest.fixture(autouse=True)
def _reset_registry():
    clear_registry()
    yield
    clear_registry()


class FakeSession:
    def __init__(self):
        self.added = []
        self.committed = False

    def add(self, obj):
        self.added.append(obj)
        obj.id = uuid.uuid4()

    async def commit(self):
        self.committed = True

    async def refresh(self, obj):
        pass


@pytest.mark.asyncio
async def test_publish_event_enqueues_registered_handlers(monkeypatch):
    calls = []

    @on_event(EventType.SCENE_SENTINEL2_INGESTED)
    async def handle_scene(ctx, **kwargs):
        calls.append(kwargs)

    fake_pool = AsyncMock()
    monkeypatch.setattr(bus, "get_arq_pool", AsyncMock(return_value=fake_pool))

    session = FakeSession()
    aoi_id = uuid.uuid4()
    payload = EventPayload(aoi_id=aoi_id, data={"scene_id": "S2A_TEST"})

    event_log = await bus.publish_event(session, EventType.SCENE_SENTINEL2_INGESTED, payload)

    assert session.committed is True
    assert event_log in session.added

    fake_pool.enqueue_job.assert_called_once()
    call_args = fake_pool.enqueue_job.call_args
    assert call_args.args[0] == "handle_scene"
    assert call_args.kwargs["aoi_id"] == str(aoi_id)
    assert call_args.kwargs["data"] == {"scene_id": "S2A_TEST"}

    fake_pool.publish.assert_not_called()


@pytest.mark.asyncio
async def test_publish_event_fans_out_alert_worthy_events(monkeypatch):
    fake_pool = AsyncMock()
    monkeypatch.setattr(bus, "get_arq_pool", AsyncMock(return_value=fake_pool))

    session = FakeSession()
    payload = EventPayload(data={"magnitude": 5.2})

    await bus.publish_event(session, EventType.SEISMIC_EVENT_DETECTED, payload)

    fake_pool.publish.assert_called_once()
    channel, message = fake_pool.publish.call_args.args
    assert channel == "ws:alerts"
    assert "magnitude" in message


@pytest.mark.asyncio
async def test_publish_event_no_handlers_registered_is_a_noop_enqueue(monkeypatch):
    fake_pool = AsyncMock()
    monkeypatch.setattr(bus, "get_arq_pool", AsyncMock(return_value=fake_pool))

    session = FakeSession()
    payload = EventPayload()

    await bus.publish_event(session, EventType.ANNOTATION_CREATED, payload)

    fake_pool.enqueue_job.assert_not_called()
