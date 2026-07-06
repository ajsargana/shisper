"""Import every model module so Base.metadata is fully populated for Alembic
autogenerate and for test schema creation."""

from app.db.base import Base
from app.db.models.annotations import Annotation
from app.db.models.aoi import AOI
from app.db.models.analysis import AnalysisRun
from app.db.models.dem import DEMTile
from app.db.models.events import EventLog
from app.db.models.metrics import GlacierMetric, HydrologyMetric, LakeMetric, SnowCoverMetric
from app.db.models.rasters import RasterProduct
from app.db.models.risk import Alert, RiskAssessment, RiskFactorContribution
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
    "DEMTile",
    "EventLog",
    "GlacierMetric",
    "HydrologyMetric",
    "LakeMetric",
    "RasterProduct",
    "RiskAssessment",
    "RiskFactorContribution",
    "SatelliteScene",
    "SeismicAOIRelevance",
    "SeismicEvent",
    "SnowCoverMetric",
    "VectorFeature",
    "WeatherForecast",
    "WeatherObservation",
]
