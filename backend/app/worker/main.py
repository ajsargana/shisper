import importlib

from arq import cron
from arq.connections import RedisSettings

from app.config import get_settings
from app.core.logging import configure_logging
from app.events.registry import registered_handlers
from app.ingestion.cdse_sentinel import poll_cdse
from app.ingestion.earthdata import poll_earthdata
from app.ingestion.open_meteo import poll_open_meteo
from app.ingestion.sentinel_stac import poll_sentinel_stac
from app.ingestion.usgs_earthquake import poll_usgs_earthquakes
from app.plugins.bootstrap import load_all_plugins

settings = get_settings()
configure_logging(settings.log_level)
load_all_plugins()  # also transitively imports the cloud_mask/water_segmentation/
                     # lake_metrics service modules, registering their @on_event handlers

# Every module that defines @on_event-decorated handlers must be listed here so
# importing this module registers them before WorkerSettings.functions is built
# below, IF it isn't already imported transitively by load_all_plugins() above.
HANDLER_MODULES: list[str] = []

for _module_path in HANDLER_MODULES:
    importlib.import_module(_module_path)


async def noop(ctx) -> str:
    """Placeholder task proving the worker can execute a job end-to-end before
    any real handlers are registered. Harmless to leave registered once real
    handlers exist."""
    return "ok"


class WorkerSettings:
    functions = [
        noop, poll_open_meteo, poll_usgs_earthquakes, poll_sentinel_stac,
        poll_cdse, poll_earthdata,
        *registered_handlers(),
    ]
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    cron_jobs = [
        cron(poll_open_meteo, minute=0, run_at_startup=True),
        cron(poll_usgs_earthquakes, minute={0, 15, 30, 45}, run_at_startup=True),
        cron(poll_sentinel_stac, hour={0, 6, 12, 18}, run_at_startup=True),
        # cdse_sentinel/earthdata are disabled by default (config
        # data_sources.*.enabled: false) until credentials are supplied, so
        # these ticks are cheap no-ops in the meantime — no run_at_startup.
        cron(poll_cdse, hour=1),
        cron(poll_earthdata, hour=2),
    ]
