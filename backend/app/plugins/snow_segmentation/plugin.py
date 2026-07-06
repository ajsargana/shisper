from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.registry import register_plugin
from app.plugins.snow_segmentation.service import PLUGIN_VERSION, run_snow_segmentation


class SnowSegmentationPlugin(AnalysisPlugin):
    name = "snow_segmentation"
    version = PLUGIN_VERSION
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        metric = await run_snow_segmentation(ctx.db, ctx.aoi, ctx.extra["scene"])
        return PluginResult(
            status="success",
            outputs={"snow_cover_metric_id": str(metric.id), "snow_fraction_pct": metric.snow_fraction_pct},
        )


register_plugin(SnowSegmentationPlugin())
