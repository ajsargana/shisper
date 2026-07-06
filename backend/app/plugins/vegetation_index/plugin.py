from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.registry import register_plugin
from app.plugins.vegetation_index.service import PLUGIN_VERSION, run_vegetation_index


class VegetationIndexPlugin(AnalysisPlugin):
    name = "vegetation_index"
    version = PLUGIN_VERSION
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        raster = await run_vegetation_index(ctx.db, ctx.aoi, ctx.extra["scene"])
        return PluginResult(status="success", outputs={"ndvi_raster_id": str(raster.id)})


register_plugin(VegetationIndexPlugin())
