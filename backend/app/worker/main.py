import importlib

from arq import cron
from arq.connections import RedisSettings

from app.config import get_settings
from app.core.logging import configure_logging
from app.events.registry import registered_handlers
from app.ingestion.cdse_sentinel import poll_cdse
from app.ingestion.earthdata import poll_earthdata
from app.ingestion.era5 import poll_era5
from app.ingestion.insar_hyp3 import poll_insar_jobs
from app.ingestion.open_meteo import poll_open_meteo
from app.ingestion.sentinel_stac import poll_sentinel_stac
from app.ingestion.smap import poll_smap
from app.ingestion.usgs_earthquake import poll_usgs_earthquakes
from app.plugins.bootstrap import load_all_plugins
from app.plugins.rainfall_analysis.service import poll_rainfall_analysis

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
        poll_cdse, poll_earthdata, poll_rainfall_analysis, poll_era5, poll_smap,
        poll_insar_jobs,
        *registered_handlers(),
    ]
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    cron_jobs = [
        # 600s (arq default is 300s): the multi-location call fetches every
        # active AOI's grid cell in 1-2 requests, but Open-Meteo occasionally
        # answers slowly/with a 503; a run that gets killed by too tight a
        # timeout gets retried while the killed run's connection is still
        # unwinding, which is what produced two genuinely overlapping runs
        # racing on the same rows (see _persist_open_meteo's docstring).
        cron(poll_open_meteo, minute=0, run_at_startup=True, timeout=600),
        cron(poll_usgs_earthquakes, minute={0, 15, 30, 45}, run_at_startup=True),
        cron(poll_sentinel_stac, hour={0, 6, 12, 18}, run_at_startup=True),
        # cdse_sentinel/earthdata are disabled by default (config
        # data_sources.*.enabled: false) until credentials are supplied, so
        # these ticks are cheap no-ops in the meantime — no run_at_startup.
        cron(poll_cdse, hour=1),
        cron(poll_earthdata, hour=2),
        # DB-only, no external call -- safe to re-derive every time fresh weather
        # lands, shortly after the :00 open_meteo tick above.
        cron(poll_rainfall_analysis, minute=5, run_at_startup=True),
        # Real reanalysis/satellite fetches with per-day DB dedup baked in
        # (re-running is a cheap no-op for days already ingested) -- daily
        # cadence matches their own publication latency, no run_at_startup
        # since these are slower than the lightweight sources above.
        cron(poll_era5, hour=3),
        cron(poll_smap, hour=4),
        # InSAR jobs are submitted manually (HyP3 quota/cost), but once
        # submitted nothing was polling them to completion. Checking is cheap:
        # a no-op query when no jobs are pending, real HyP3 auth only happens
        # if there's something to check. Every 6h matches typical GAMMA runtime.
        # Real per-job work (downloading a ~150MB product, then rasterio-
        # masking a 100+-segment corridor) can genuinely exceed arq's
        # default 300s job timeout -- live-observed causing 12+ hours of
        # this poll silently doing real work and then losing all of it on
        # timeout (see the per-job `db.commit()` fix in
        # `check_and_process_insar_jobs`). 1800s gives one real job's full
        # download+extract cycle room to complete even under a degraded
        # connection; the per-job commit means a batch that still runs long
        # just makes steady progress across successive polls instead of
        # redoing everything from zero each time.
        cron(poll_insar_jobs, hour={1, 7, 13, 19}, minute=0, run_at_startup=True, timeout=1800),
    ]
