"""Stub: landslide detection/susceptibility mapping from a trained classifier
over optical + DEM-derived features (slope, curvature, land cover change),
typically trained on a labeled landslide inventory. No labeled inventory for
the Immit Valley / Ghizer District is available in v1 — dem_hydrology's slope layer is a real
building block for this later, but classification itself isn't implemented."""

from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.registry import register_plugin


class LandslideDetectionPlugin(AnalysisPlugin):
    name = "landslide_detection"
    version = "0.0.0-stub"
    status = PluginStatus.STUB

    async def run(self, ctx: PluginContext) -> PluginResult:
        return PluginResult(
            status="stub",
            message=(
                "Landslide detection requires a classifier trained on a labeled landslide "
                "inventory, which isn't available for this AOI in v1."
            ),
        )


register_plugin(LandslideDetectionPlugin())
