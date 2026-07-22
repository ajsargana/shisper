import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, UUIDPKMixin


class WeatherObservation(Base, UUIDPKMixin):
    __tablename__ = "weather_observations"
    __table_args__ = (
        UniqueConstraint("aoi_id", "source", "observed_at", name="uq_weather_observations_aoi_source_time"),
    )

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String, nullable=False, default="open_meteo")
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    precipitation_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    rain_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    snowfall_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    wind_speed_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    relative_humidity_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    shortwave_radiation_wm2: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Real FAO-56 Penman-Monteith reference evapotranspiration, computed by
    # Open-Meteo itself (not derived here) -- verified live via the
    # `et0_fao_evapotranspiration` hourly variable.
    evapotranspiration_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)


class WeatherForecast(Base, UUIDPKMixin):
    __tablename__ = "weather_forecasts"
    __table_args__ = (
        UniqueConstraint(
            "aoi_id", "source", "forecast_issued_at", "valid_at",
            name="uq_weather_forecasts_aoi_source_issued_valid",
        ),
    )

    aoi_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("aois.id"), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String, nullable=False, default="open_meteo")
    forecast_issued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    valid_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    precipitation_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    precipitation_probability_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    snowfall_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    wind_speed_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
