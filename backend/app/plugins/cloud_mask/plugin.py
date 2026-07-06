from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.cloud_mask.service import PLUGIN_VERSION, run_cloud_mask
from app.plugins.registry import register_plugin


class CloudMaskPlugin(AnalysisPlugin):
    name = "cloud_mask"
    version = PLUGIN_VERSION
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        raster = await run_cloud_mask(ctx.db, ctx.aoi, ctx.extra["scene"])
        return PluginResult(status="success", outputs={"raster_product_id": str(raster.id)})


register_plugin(CloudMaskPlugin())
