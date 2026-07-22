from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.registry import register_plugin
from app.plugins.vegetation_change_detection.service import (
    PLUGIN_VERSION,
    run_vegetation_change_detection,
)


class VegetationChangeDetectionPlugin(AnalysisPlugin):
    name = "vegetation_change_detection"
    version = PLUGIN_VERSION
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        raster = await run_vegetation_change_detection(
            ctx.db, ctx.aoi, ctx.extra["scene"], ctx.extra["ndvi_raster"]
        )
        return PluginResult(
            status="success",
            outputs={"ndvi_change_raster_id": str(raster.id) if raster else None},
        )


register_plugin(VegetationChangeDetectionPlugin())
