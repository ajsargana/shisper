"""Thin AnalysisPlugin adapter around service.run_dem_hydrology, so this real
v1 plugin shows up in the same registry/contract as the stubs (GET /plugins,
uniform status reporting) without disturbing its existing direct callers
(the admin run-now endpoint, and eventually the DEM_HYDROLOGY event chain)."""

from app.plugins.base import AnalysisPlugin, PluginContext, PluginResult, PluginStatus
from app.plugins.dem_hydrology.service import PLUGIN_VERSION, run_dem_hydrology
from app.plugins.registry import register_plugin


class DemHydrologyPlugin(AnalysisPlugin):
    name = "dem_hydrology"
    version = PLUGIN_VERSION
    status = PluginStatus.IMPLEMENTED

    async def run(self, ctx: PluginContext) -> PluginResult:
        dem_tile = ctx.extra["dem_tile"]
        result = await run_dem_hydrology(ctx.db, ctx.aoi, dem_tile)
        return PluginResult(status="success", outputs=result, metrics=result)


register_plugin(DemHydrologyPlugin())
