from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://badsawat:badsawat_dev_password@localhost:5432/badsawat"
    redis_url: str = "redis://localhost:6379/0"

    data_dir: str = "/data"
    aoi_config_dir: str = "/srv/app/config/aois"
    default_aoi_code: str = "badsawat_lake"

    corridor_config_dir: str = "/srv/app/config/corridors"
    overpass_api_url: str = "https://overpass-api.de/api/interpreter"

    cdse_client_id: str = ""
    cdse_client_secret: str = ""

    earthdata_username: str = ""
    earthdata_password: str = ""

    # Copernicus Climate Data Store (ERA5) -- a *different* service from CDSE
    # above (data.space.copernicus.eu, for Sentinel imagery). CDS
    # (cds.climate.copernicus.eu) issues a single personal access token from
    # your profile page under the unified 2024+ CDS API -- no separate UID.
    cds_api_url: str = "https://cds.climate.copernicus.eu/api"
    cds_api_key: str = ""

    sentinel_stac_url: str = "https://earth-search.aws.element84.com/v1"
    open_meteo_forecast_url: str = "https://api.open-meteo.com/v1/forecast"
    open_meteo_archive_url: str = "https://archive-api.open-meteo.com/v1/archive"
    usgs_earthquake_url: str = "https://earthquake.usgs.gov/fdsnws/event/1/query"
    soilgrids_url: str = "https://rest.isric.org/soilgrids/v2.0/properties/query"

    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
