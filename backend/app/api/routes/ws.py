import asyncio
import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import select

from app.db.models.aoi import AOI
from app.db.session import get_sessionmaker
from app.events.pubsub import get_redis_client

router = APIRouter(tags=["ws"])

ALERTS_CHANNEL = "ws:alerts"


async def _forward_redis_to_websocket(websocket: WebSocket, pubsub, aoi_id_filter: str | None) -> None:
    async for message in pubsub.listen():
        if message["type"] != "message":
            continue
        payload = json.loads(message["data"])
        if aoi_id_filter is not None and payload.get("aoi_id") != aoi_id_filter:
            continue
        await websocket.send_json(payload)


async def _watch_for_client_disconnect(websocket: WebSocket) -> None:
    """This is a server-push-only socket — we never expect the client to send
    anything — but we still need to await `receive()` so a client-initiated
    close is noticed promptly instead of leaving the redis-listen task (and
    its subscription) running indefinitely. Without this, a client that drops
    without a clean close handshake leaks a connection + subscription for the
    life of the process, and (as observed during development) can even block
    uvicorn's graceful shutdown/reload waiting for the task to exit.

    `receive()` returns the raw ASGI message rather than raising on
    disconnect — calling it again after a disconnect message raises
    RuntimeError, so this returns as soon as one arrives instead of looping."""
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            return


@router.websocket("/ws/alerts")
async def ws_alerts(websocket: WebSocket, aoi_code: str | None = None) -> None:
    """Streams alert-worthy events (GLOF risk tier changes, new seismic
    events) as they're published to the `ws:alerts` Redis channel by
    `events.bus.publish_event`. Pass `?aoi_code=badsawat_lake` to filter to one
    AOI; omit it to receive alerts for every AOI."""
    await websocket.accept()

    aoi_id_filter: str | None = None
    if aoi_code is not None:
        sessionmaker = get_sessionmaker()
        async with sessionmaker() as db:
            aoi = (await db.execute(select(AOI).where(AOI.code == aoi_code))).scalar_one_or_none()
        if aoi is None:
            await websocket.send_json({"error": f"unknown aoi_code '{aoi_code}'"})
            await websocket.close()
            return
        aoi_id_filter = str(aoi.id)

    redis = await get_redis_client()
    pubsub = redis.pubsub()
    await pubsub.subscribe(ALERTS_CHANNEL)

    forward_task = asyncio.ensure_future(_forward_redis_to_websocket(websocket, pubsub, aoi_id_filter))
    disconnect_task = asyncio.ensure_future(_watch_for_client_disconnect(websocket))

    try:
        done, pending = await asyncio.wait(
            {forward_task, disconnect_task}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
        for task in done:
            exc = task.exception() if not task.cancelled() else None
            if exc is not None and not isinstance(exc, WebSocketDisconnect):
                raise exc
    except WebSocketDisconnect:
        pass
    finally:
        forward_task.cancel()
        disconnect_task.cancel()
        await pubsub.unsubscribe(ALERTS_CHANNEL)
        await pubsub.aclose()
