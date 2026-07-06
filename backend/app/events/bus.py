import asyncio
import json
from datetime import datetime, timezone

from arq import ArqRedis
from arq.connections import RedisSettings, create_pool
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models.events import EventLog
from app.events.registry import handlers_for
from app.events.types import ALERT_WORTHY_EVENTS, EventPayload, EventType

_pool: ArqRedis | None = None
_pool_lock = asyncio.Lock()


async def get_arq_pool() -> ArqRedis:
    global _pool
    if _pool is None:
        async with _pool_lock:
            if _pool is None:
                settings = get_settings()
                _pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    return _pool


async def publish_event(
    db: AsyncSession,
    event_type: EventType,
    payload: EventPayload,
) -> EventLog:
    """The single mechanism that wires every chain in the system: log the event,
    enqueue an arq job per registered handler, and fan out to WebSocket
    subscribers for alert-worthy event types."""
    event_log = EventLog(
        event_type=event_type.value,
        aoi_id=payload.aoi_id,
        payload=payload.model_dump(mode="json"),
        published_at=datetime.now(timezone.utc),
    )
    db.add(event_log)
    await db.commit()
    await db.refresh(event_log)

    pool = await get_arq_pool()
    for handler_name in handlers_for(event_type):
        await pool.enqueue_job(
            handler_name,
            event_id=str(event_log.id),
            aoi_id=str(payload.aoi_id) if payload.aoi_id else None,
            occurred_at=payload.occurred_at.isoformat(),
            data=payload.data,
        )

    if event_type in ALERT_WORTHY_EVENTS:
        message = event_log.payload | {
            "event_type": event_type.value,
            "event_id": str(event_log.id),
        }
        await pool.publish("ws:alerts", json.dumps(message, default=str))

    return event_log
