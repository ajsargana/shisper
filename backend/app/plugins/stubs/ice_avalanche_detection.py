"""Stub: ice avalanche detection (hanging glacier/serac collapse events)
typically needs high-cadence optical/SAR change detection tuned to short-lived
debris signatures, or a trained detector on labeled avalanche events. Neither
is available in v1; Sentinel revisit cadence (days) is also coarse relative to
how quickly these events occur and get buried/melted."""

from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.registry import register_plugin


class IceAvalancheDetectionPlugin(AnalysisPlugin):
    name = "ice_avalanche_detection"
    version = "0.0.0-stub"
    status = PluginStatus.STUB

    async def run(self, ctx: PluginContext) -> PluginResult:
        return PluginResult(
            status="stub",
            message=(
                "Ice avalanche detection requires high-cadence change detection or a trained "
                "detector on labeled events, not available in v1."
            ),
        )


register_plugin(IceAvalancheDetectionPlugin())
