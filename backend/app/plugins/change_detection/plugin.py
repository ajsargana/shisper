from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.change_detection.service import PLUGIN_VERSION, run_change_detection
from app.plugins.registry import register_plugin


class ChangeDetectionPlugin(AnalysisPlugin):
    name = "change_detection"
    version = PLUGIN_VERSION
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        raster = await run_change_detection(
            ctx.db, ctx.aoi, ctx.extra["scene"], ctx.extra["water_mask_raster"]
        )
        return PluginResult(
            status="success",
            outputs={"change_mask_raster_id": str(raster.id) if raster else None},
        )


register_plugin(ChangeDetectionPlugin())
