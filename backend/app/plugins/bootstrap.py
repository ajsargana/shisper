"""Importing each plugin module triggers its `register_plugin(...)` call at
module load time. Both the FastAPI app and the arq worker call
`load_all_plugins()` at startup so GET /plugins and the risk engine see a
complete registry regardless of which process is asking."""

import importlib

PLUGIN_MODULES = [
    "app.plugins.dem_hydrology.plugin",
    "app.plugins.segment_terrain_analysis.plugin",
    "app.plugins.rainfall_analysis.plugin",
    "app.plugins.hydrology_analysis.plugin",
    "app.plugins.cloud_mask.plugin",
    "app.plugins.water_segmentation.plugin",
    "app.plugins.lake_metrics.plugin",
    "app.plugins.snow_segmentation.plugin",
    "app.plugins.vegetation_index.plugin",
    "app.plugins.vegetation_change_detection.plugin",
    "app.plugins.bare_soil_index.plugin",
    "app.plugins.change_detection.plugin",
    "app.plugins.glof_risk_engine.plugin",
    "app.plugins.landslide_hazard_engine.plugin",
    "app.plugins.susceptibility_mapping.plugin",
    "app.plugins.stubs.glacier_velocity_estimation",
    "app.plugins.stubs.rockfall_detection",
    "app.plugins.stubs.landslide_detection",
    "app.plugins.stubs.moraine_stability_assessment",
    "app.plugins.stubs.ice_avalanche_detection",
    "app.plugins.stubs.infrastructure_object_detection",
]


def load_all_plugins() -> None:
    for module_path in PLUGIN_MODULES:
        importlib.import_module(module_path)
