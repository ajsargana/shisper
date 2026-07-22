"""Thin AnalysisPlugin adapter around service.run_susceptibility_mapping,
mirroring plugins/segment_terrain_analysis/plugin.py's pattern."""

from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.registry import register_plugin
from app.plugins.susceptibility_mapping.service import PLUGIN_VERSION, run_susceptibility_mapping


class SusceptibilityMappingPlugin(AnalysisPlugin):
    name = "susceptibility_mapping"
    version = PLUGIN_VERSION
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        result = await run_susceptibility_mapping(ctx.db, ctx.aoi)
        status = "error" if "error" in result else "success"
        return PluginResult(status=status, outputs=result, metrics=result)


register_plugin(SusceptibilityMappingPlugin())
