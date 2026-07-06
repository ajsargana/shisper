"""Stub: glacier surface velocity from feature/offset tracking between
repeat Sentinel-1/2 acquisitions (e.g. cross-correlation of SAR speckle
patterns, or optical feature tracking as in ITS_LIVE/autoRIFT). Needs a
validated offset-tracking pipeline and enough repeat-pass imagery to be
meaningful — not implemented in v1."""

from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.registry import register_plugin


class GlacierVelocityEstimationPlugin(AnalysisPlugin):
    name = "glacier_velocity_estimation"
    version = "0.0.0-stub"
    status = PluginStatus.STUB

    async def run(self, ctx: PluginContext) -> PluginResult:
        return PluginResult(
            status="stub",
            message=(
                "Glacier velocity estimation requires repeat-pass offset tracking "
                "(SAR cross-correlation or optical feature tracking) not implemented in v1."
            ),
        )


register_plugin(GlacierVelocityEstimationPlugin())
