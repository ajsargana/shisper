import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class EventType(str, Enum):
    SCENE_SENTINEL2_INGESTED = "scene.sentinel2.ingested"
    SCENE_SENTINEL1_INGESTED = "scene.sentinel1.ingested"
    SCENE_LANDSAT_INGESTED = "scene.landsat.ingested"
    RASTER_CLOUD_MASK_COMPLETED = "raster.cloud_mask.completed"
    RASTER_WATER_SEGMENTATION_COMPLETED = "raster.water_segmentation.completed"
    RASTER_SNOW_SEGMENTATION_COMPLETED = "raster.snow_segmentation.completed"
    RASTER_VEGETATION_INDEX_COMPLETED = "raster.vegetation_index.completed"
    RASTER_VEGETATION_CHANGE_COMPLETED = "raster.vegetation_change.completed"
    RASTER_BARE_SOIL_INDEX_COMPLETED = "raster.bare_soil_index.completed"
    RASTER_CHANGE_DETECTION_COMPLETED = "raster.change_detection.completed"
    DEM_HYDROLOGY_COMPLETED = "dem.hydrology.completed"
    SEGMENT_TERRAIN_COMPLETED = "segment.terrain.completed"
    WEATHER_OBSERVATION_INGESTED = "weather.observation.ingested"
    WEATHER_FORECAST_INGESTED = "weather.forecast.ingested"
    SEISMIC_EVENT_DETECTED = "seismic.event.detected"
    METRICS_LAKE_RECALCULATED = "metrics.lake.recalculated"
    METRICS_GLACIER_RECALCULATED = "metrics.glacier.recalculated"
    METRICS_SNOW_RECALCULATED = "metrics.snow.recalculated"
    METRICS_RAINFALL_RECALCULATED = "metrics.rainfall.recalculated"
    RISK_GLOF_RECALCULATED = "risk.glof.recalculated"
    RISK_GLOF_THRESHOLD_CROSSED = "risk.glof.threshold_crossed"
    RISK_LANDSLIDE_RECALCULATED = "risk.landslide.recalculated"
    RISK_LANDSLIDE_THRESHOLD_CROSSED = "risk.landslide.threshold_crossed"
    # Forecast counterpart to the two above -- projected from Open-Meteo
    # forecast rainfall rather than observed conditions (see
    # landslide_hazard_engine.gather_factors_forecast/
    # recalc_landslide_hazard_forecast). No GLOF equivalent: GLOF has no
    # historical-event calibration to anchor a forecast version to.
    RISK_LANDSLIDE_FORECAST_RECALCULATED = "risk.landslide_forecast.recalculated"
    RISK_LANDSLIDE_FORECAST_THRESHOLD_CROSSED = "risk.landslide_forecast.threshold_crossed"
    ANNOTATION_CREATED = "annotation.created"


# Alert-worthy events also get fanned out over the `ws:alerts` Redis pubsub channel
# for live WebSocket delivery, in addition to the normal arq handler dispatch.
ALERT_WORTHY_EVENTS = {
    EventType.RISK_GLOF_THRESHOLD_CROSSED,
    EventType.RISK_LANDSLIDE_THRESHOLD_CROSSED,
    EventType.RISK_LANDSLIDE_FORECAST_THRESHOLD_CROSSED,
    EventType.SEISMIC_EVENT_DETECTED,
}


class EventPayload(BaseModel):
    """Common envelope for every event on the bus. `data` carries event-specific
    refs (e.g. scene_id, raster_product_id) — kept as a dict rather than one
    pydantic subclass per EventType to avoid 17 near-identical classes for v1;
    revisit if/when handlers need stronger per-type typing."""

    aoi_id: uuid.UUID | None = None
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    data: dict[str, Any] = Field(default_factory=dict)
