"""Stub: rockfall detection from repeat high-resolution imagery / point clouds
(change detection tuned to small talus-slope displacement signatures) or a
trained detector on labeled rockfall scars. Neither labeled training data nor
sufficiently high-resolution repeat imagery is available in v1."""

from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.registry import register_plugin


class RockfallDetectionPlugin(AnalysisPlugin):
    name = "rockfall_detection"
    version = "0.0.0-stub"
    status = PluginStatus.STUB

    async def run(self, ctx: PluginContext) -> PluginResult:
        return PluginResult(
            status="stub",
            message=(
                "Rockfall detection requires a trained detector or high-resolution repeat "
                "imagery/point clouds not available in v1."
            ),
        )


register_plugin(RockfallDetectionPlugin())
