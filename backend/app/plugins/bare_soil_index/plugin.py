from app.plugins.bare_soil_index.service import PLUGIN_VERSION, run_bare_soil_index
from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.registry import register_plugin


class BareSoilIndexPlugin(AnalysisPlugin):
    name = "bare_soil_index"
    version = PLUGIN_VERSION
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        raster = await run_bare_soil_index(ctx.db, ctx.aoi, ctx.extra["scene"])
        return PluginResult(status="success", outputs={"bsi_raster_id": str(raster.id)})


register_plugin(BareSoilIndexPlugin())
