"""Thin AnalysisPlugin adapter around service.compute_rainfall_metrics."""

from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.rainfall_analysis.service import PLUGIN_VERSION, compute_rainfall_metrics
from app.plugins.registry import register_plugin


class RainfallAnalysisPlugin(AnalysisPlugin):
    name = "rainfall_analysis"
    version = PLUGIN_VERSION
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        result = await compute_rainfall_metrics(ctx.db, ctx.aoi)
        return PluginResult(status="success", outputs=result, metrics=result)


register_plugin(RainfallAnalysisPlugin())
