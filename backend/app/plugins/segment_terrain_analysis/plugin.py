"""Thin AnalysisPlugin adapter around service.run_segment_terrain_analysis,
mirroring plugins/dem_hydrology/plugin.py's pattern."""

from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.registry import register_plugin
from app.plugins.segment_terrain_analysis.service import PLUGIN_VERSION, run_segment_terrain_analysis


class SegmentTerrainAnalysisPlugin(AnalysisPlugin):
    name = "segment_terrain_analysis"
    version = PLUGIN_VERSION
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        dem_tile = ctx.extra["dem_tile"]
        result = await run_segment_terrain_analysis(ctx.db, ctx.aoi, dem_tile)
        return PluginResult(status="success", outputs=result, metrics=result)


register_plugin(SegmentTerrainAnalysisPlugin())
