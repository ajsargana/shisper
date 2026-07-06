from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.registry import register_plugin
from app.plugins.water_segmentation.service import PLUGIN_VERSION, run_water_segmentation


class WaterSegmentationPlugin(AnalysisPlugin):
    name = "water_segmentation"
    version = PLUGIN_VERSION
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        water_mask_raster, lake_feature = await run_water_segmentation(
            ctx.db, ctx.aoi, ctx.extra["scene"], ctx.extra["cloud_mask_raster"]
        )
        return PluginResult(
            status="success",
            outputs={
                "water_mask_raster_id": str(water_mask_raster.id),
                "lake_extent_feature_id": str(lake_feature.id) if lake_feature else None,
            },
        )


register_plugin(WaterSegmentationPlugin())
