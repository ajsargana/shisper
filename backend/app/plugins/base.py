"""The contract every analysis module — real or stub — conforms to. Stub
modules (those needing trained deep learning / data we don't have in v1) never
fabricate a numeric result: they always return status="stub" with an
explanatory message, so the GLOF risk engine and API consumers can tell
"genuinely computed" apart from "not implemented yet" rather than silently
treating a missing model as a zero."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel


class PluginStatus(str, Enum):
    IMPLEMENTED = "implemented"
    STUB = "stub"


class PluginResult(BaseModel):
    status: Literal["success", "stub", "error"]
    outputs: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    message: str | None = None


@dataclass
class PluginContext:
    """Deliberately loose (not a strict pydantic schema): different plugins
    need different inputs (AOI + DEM tile, AOI + raster product, ...). `db`
    and `aoi` are typed as Any here to avoid a hard import cycle with
    app.db.models / SQLAlchemy's AsyncSession from this low-level module."""

    db: Any
    aoi: Any
    extra: dict[str, Any] = field(default_factory=dict)


class AnalysisPlugin(ABC):
    name: str
    version: str
    status: PluginStatus

    @abstractmethod
    async def run(self, ctx: PluginContext) -> PluginResult: ...
