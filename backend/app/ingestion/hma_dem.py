"""NASA/NSIDC High Mountain Asia 8m DEM mosaic adapter (HMA_DEM8m_MOS,
Shean et al. -- DigitalGlobe/Maxar stereo-derived, ~8m *real* information
content, unlike the ALOS PALSAR RTC "12.5m" DEM which is live-verified
(2026-07-12, NASA's own project page) to be SRTM 30m oversampled to 12.5m
pixel spacing with an explicit "should not be used in place of a regular
DEM" disclaimer.

Coverage live-verified via CMR granule search for the thakot_dasu_kkh
corridor bbox: 5 mosaic tiles (~200-350MB each) fully bracket the corridor.
Known, disclosed caveats of this dataset: mosaics are composited from
2002-2016 stereo acquisitions (not a single epoch), contain real voids
where no cloud-free stereo existed (consumers must handle NaN -- the
susceptibility pipeline falls back to GLO-30-derived values per pixel and
records the true-8m fraction), and heights are WGS84-ellipsoidal --
irrelevant for slope/curvature/TWI, which only use relative gradients.

Used ONLY by the per-pixel susceptibility raster layer. The segment hazard
engine's terrain metrics deliberately stay on Copernicus GLO-30: its
thresholds/weights were reasoned against 30m terrain statistics, and
silently mixing DEM sources would shift every calibrated segment score."""

import logging
from pathlib import Path

from app.config import get_settings

logger = logging.getLogger(__name__)

SHORT_NAME = "HMA_DEM8m_MOS"
SOURCE = "hma_dem8m_mos_v001"
NOMINAL_RESOLUTION_M = 8.0
NODATA = -9999.0


def _ensure_earthdata_env() -> None:
    """See gpm_imerg.py's identical helper -- earthaccess's 'environment'
    login strategy reads os.environ directly; Settings loads .env via
    pydantic-settings, which doesn't necessarily populate os.environ."""
    import os

    settings = get_settings()
    os.environ.setdefault("EARTHDATA_USERNAME", settings.earthdata_username)
    os.environ.setdefault("EARTHDATA_PASSWORD", settings.earthdata_password)


def tif_url_from_umm(entry) -> str | None:
    """The mosaic granule's single data file -- the https .tif RelatedUrl
    (same extraction convention as landsat_hls._band_urls)."""
    for link in entry.get("umm", {}).get("RelatedUrls", []):
        url = link.get("URL", "")
        if url.startswith("https://") and url.endswith(".tif"):
            return url
    return None


def fetch_hma_tiles_for_bbox(bbox: tuple[float, float, float, float]) -> list[Path]:
    """Synchronous (earthaccess has no native async API) -- run via
    asyncio.to_thread. Returns local paths of every HMA 8m mosaic tile
    intersecting `bbox` (lon/lat), downloading (once -- cached by filename
    in _hma_dem_cache/) whatever isn't already on disk. Empty list when
    credentials are missing or no tiles cover the bbox -- callers treat
    that as 'high-res source unavailable', not an error."""
    import earthaccess

    _ensure_earthdata_env()
    auth = earthaccess.login(strategy="environment")
    if not auth.authenticated:
        logger.warning("HMA 8m DEM: Earthdata credentials missing/invalid -- high-res DEM unavailable")
        return []

    settings = get_settings()
    cache_dir = Path(settings.data_dir) / "_hma_dem_cache"

    results = earthaccess.search_data(short_name=SHORT_NAME, bounding_box=bbox)

    local_paths: list[Path] = []
    missing_urls: list[str] = []
    for entry in results:
        url = tif_url_from_umm(entry)
        if url is None:
            continue
        dest = cache_dir / Path(url).name
        local_paths.append(dest)
        if not dest.exists():
            missing_urls.append(url)

    if missing_urls:
        cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info("HMA 8m DEM: downloading %d tile(s) (~200-350MB each, one-time)", len(missing_urls))
        earthaccess.download(missing_urls, str(cache_dir))

    return [p for p in local_paths if p.exists()]
