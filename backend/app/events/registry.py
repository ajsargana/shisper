"""Maps EventType -> the arq task function names that should run when it fires.
Handlers register themselves with `@on_event(...)` at import time; `bus.publish_event`
looks up this map to know which arq jobs to enqueue for a given event."""

from collections.abc import Callable
from typing import Any

from app.events.types import EventType

_REGISTRY: dict[EventType, list[str]] = {}
_HANDLER_FUNCS: dict[str, Callable[..., Any]] = {}


def on_event(*event_types: EventType) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Registers an arq task function to run when any of `event_types` fires.
    `bus.publish_event` looks up handler names for a given EventType; the worker
    process looks up `registered_handlers()` to build its arq `functions` list."""

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        _HANDLER_FUNCS[func.__name__] = func
        for event_type in event_types:
            _REGISTRY.setdefault(event_type, []).append(func.__name__)
        return func

    return decorator


def handlers_for(event_type: EventType) -> list[str]:
    return list(_REGISTRY.get(event_type, []))


def registered_handlers() -> list[Callable[..., Any]]:
    return list(_HANDLER_FUNCS.values())


def all_registrations() -> dict[EventType, list[str]]:
    return {k: list(v) for k, v in _REGISTRY.items()}


def clear_registry() -> None:
    """Test-only: reset registrations between test cases."""
    _REGISTRY.clear()
    _HANDLER_FUNCS.clear()
