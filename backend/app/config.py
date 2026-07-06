from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://shisper:shisper_dev_password@localhost:5432/shisper"
    redis_url: str = "redis://localhost:6379/0"

    data_dir: str = "/data"
    aoi_config_dir: str = "/srv/app/config/aois"
    default_aoi_code: str = "shisper_lake"

    cdse_client_id: str = ""
    cdse_client_secret: str = ""

    earthdata_username: str = ""
    earthdata_password: str = ""

    sentinel_stac_url: str = "https://earth-search.aws.element84.com/v1"
    open_meteo_forecast_url: str = "https://api.open-meteo.com/v1/forecast"
    open_meteo_archive_url: str = "https://archive-api.open-meteo.com/v1/archive"
    usgs_earthquake_url: str = "https://earthquake.usgs.gov/fdsnws/event/1/query"

    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
