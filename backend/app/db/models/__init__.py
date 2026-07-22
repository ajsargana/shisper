"""Import every model module so Base.metadata is fully populated for Alembic
autogenerate and for test schema creation."""

from app.db.base import Base
from app.db.models.annotations import Annotation
from app.db.models.aoi import AOI
from app.db.models.analysis import AnalysisRun
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.dem import DEMTile
from app.db.models.events import EventLog
from app.db.models.geology import FaultTrace, LithologyMetric, SoilProperties
from app.db.models.historical_events import HistoricalLandslideEvent
from app.db.models.hydrology_features import RiverFeature
from app.db.models.infrastructure import InfrastructureObject
from app.db.models.insar import InSARDeformationMetric, InSARJob
from app.db.models.metrics import (
    ForestLossMetric,
    GlacierMetric,
    HydrologyAnalysisMetric,
    HydrologyMetric,
    LakeMetric,
    LandCoverMetric,
    RainfallClimatology,
    RainfallMetric,
    SnowCoverMetric,
    SoilMoistureMetric,
    SusceptibilityHotspotPolygon,
    SusceptibilityMetric,
    TerrainMetric,
)
from app.db.models.rasters import RasterProduct
from app.db.models.risk import Alert, RiskAssessment, RiskFactorContribution
from app.db.models.road_features import RoadFeature
from app.db.models.scenes import SatelliteScene
from app.db.models.seismic import SeismicAOIRelevance, SeismicEvent
from app.db.models.vectors import VectorFeature
from app.db.models.weather import WeatherForecast, WeatherObservation

__all__ = [
    "Base",
    "AOI",
    "Alert",
    "Annotation",
    "AnalysisRun",
    "Corridor",
    "CorridorSegment",
    "DEMTile",
    "EventLog",
    "FaultTrace",
    "ForestLossMetric",
    "GlacierMetric",
    "HistoricalLandslideEvent",
    "HydrologyAnalysisMetric",
    "HydrologyMetric",
    "InfrastructureObject",
    "InSARDeformationMetric",
    "InSARJob",
    "LakeMetric",
    "LandCoverMetric",
    "LithologyMetric",
    "RainfallClimatology",
    "RainfallMetric",
    "RasterProduct",
    "RiverFeature",
    "RiskAssessment",
    "RiskFactorContribution",
    "RoadFeature",
    "SatelliteScene",
    "SeismicAOIRelevance",
    "SeismicEvent",
    "SnowCoverMetric",
    "SoilMoistureMetric",
    "SoilProperties",
    "SusceptibilityHotspotPolygon",
    "SusceptibilityMetric",
    "TerrainMetric",
    "VectorFeature",
    "WeatherForecast",
    "WeatherObservation",
]
