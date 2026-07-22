from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.hydrology_analysis.service import PLUGIN_VERSION, run_hydrology_analysis
from app.plugins.registry import register_plugin


class HydrologyAnalysisPlugin(AnalysisPlugin):
    name = "hydrology_analysis"
    version = PLUGIN_VERSION
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        result = await run_hydrology_analysis(ctx.db, ctx.aoi)
        return PluginResult(status="success", outputs=result, metrics=result)


register_plugin(HydrologyAnalysisPlugin())
