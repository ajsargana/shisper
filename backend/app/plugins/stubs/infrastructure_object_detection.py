"""Stub: building/road/infrastructure object detection from high-resolution
optical imagery needs a trained object detector (e.g. a fine-tuned instance
segmentation model) — Sentinel-2's 10m resolution is also too coarse for
reliable building/road-level detection; would need higher-resolution imagery
plus a trained model, neither available in v1."""

from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.registry import register_plugin


class InfrastructureObjectDetectionPlugin(AnalysisPlugin):
    name = "infrastructure_object_detection"
    version = "0.0.0-stub"
    status = PluginStatus.STUB

    async def run(self, ctx: PluginContext) -> PluginResult:
        return PluginResult(
            status="stub",
            message=(
                "Infrastructure object detection requires a trained detector and "
                "higher-resolution imagery than Sentinel-2's 10m, not available in v1."
            ),
        )


register_plugin(InfrastructureObjectDetectionPlugin())
