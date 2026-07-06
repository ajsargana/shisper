from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.lake_metrics.service import PLUGIN_VERSION, recalc_lake_metrics
from app.plugins.registry import register_plugin


class LakeMetricsPlugin(AnalysisPlugin):
    name = "lake_metrics"
    version = PLUGIN_VERSION
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        metric = await recalc_lake_metrics(ctx.db, ctx.aoi, ctx.extra["lake_feature"])
        return PluginResult(
            status="success",
            outputs={"lake_metric_id": str(metric.id), "area_m2": metric.area_m2},
        )


register_plugin(LakeMetricsPlugin())
