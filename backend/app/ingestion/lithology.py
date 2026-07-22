"""Lithology adapter.

Spike outcome (live-verified 2026-07-11, per this codebase's verification
discipline -- see gem_faults.py's "live-verified" language): queried
OneGeology's own participant/country-status registry
(onegeology.org/participants/app/1gCountries.cfc?method=viewCountryStatus)
directly. Result: "Geological Survey of Pakistan" is listed as a
participant but has **no WMS/WFS service registered** -- both service
columns are empty, no endpoint URL exists. OneGeology therefore has no real
per-country lithology coverage for Pakistan to query. Per the plan this
module was built against: fall back to GLiM (Hartmann & Moosdorf 2012),
explicitly disclosed as coarse (0.5 degree / ~50km grid cells) via
`LithologyMetric.source = "glim_0.5deg_coarse"` on every row -- never
presented as fine-grained per-segment signal it isn't.

GLiM download URL: live-verified 2026-07-11 against the real handle.net DOI
redirect (hdl.handle.net/10013/epic.39939.d001, linked from the dataset's
PANGAEA record doi.pangaea.de/10.1594/PANGAEA.788537) -- `GLIM_DOWNLOAD_URL`
below. The archive's real contents were confirmed by an actual live run
against this docker stack (backend/app/api/routes/admin.py's
`/admin/ingest/lithology/run-now`, corridor thakot_dasu_kkh): it is NOT a
vector shapefile as originally assumed -- it is an ESRI ASCII Grid raster
(`glim_wgs84_0point5deg.txt.asc`, 720x360, 0.5deg cells, WGS84 lon/lat,
NODATA -9999) plus a companion `Classnames.txt` (semicolon-delimited,
quoted-string CSV with columns OBJECTID;Value_;Count_;xx) mapping each
integer grid value to GLiM's documented 2-letter lithology class code. The
original vector-based `_find_vector_file`/geopandas approach silently never
worked -- it raised `ValueError` on the very first real run since the
archive has no .shp/.gpkg/.gdb inside it at all.

Runs once per AOI boundary (like land_cover.py/soilgrids.py) -- the global
raster is downloaded once and cached, then sampled locally per AOI at its
representative point (a single 0.5-degree GLiM cell covers far more area
than any one AOI, so this is exactly as coarse as a polygon lookup would be
but far cheaper)."""

import csv
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import httpx
import rasterio
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.geo import aoi_representative_point
from app.db.models.aoi import AOI
from app.db.models.geology import LithologyMetric
from app.db.session import get_sessionmaker
from app.ingestion.common import run_for_active_aois

SOURCE = "glim_0.5deg_coarse"
SOURCE_PROVIDER = "glim_v1.0_hartmann_moosdorf_2012"
# Real PANGAEA-published DOI redirect for GLiM v1.0 (gridded to 0.5deg) --
# see module docstring for what was and wasn't live-verified about this.
GLIM_DOWNLOAD_URL = "https://hdl.handle.net/10013/epic.39939.d001"
GLIM_RASTER_FILENAME = "glim_wgs84_0point5deg.txt.asc"
GLIM_CLASSNAMES_FILENAME = "Classnames.txt"
GLIM_CLASSNAMES_VALUE_FIELD = "Value_"  # integer grid value
GLIM_CLASSNAMES_CLASS_FIELD = "xx"  # 2-letter lithology class code per GLiM's documented legend

# GLiM's documented 2-letter class codes -> a coarse landslide-susceptibility
# score (0=low, 1=high), hand-authored from the general rock-mechanics
# literature (weak/weathered/clay-rich lithologies fail more readily than
# competent crystalline rock). This is a disclosed v1 prior, not a fitted
# value -- the offline weight-calibration script (scripts/landslide_training/)
# treats `susceptibility_score` as one more raw factor to validate, not
# ground truth.
LITHOLOGY_SUSCEPTIBILITY = {
    "su": 0.75,  # unconsolidated sediments -- weak, erodible
    "ss": 0.55,  # siliciclastic sedimentary rocks
    "sm": 0.60,  # mixed sedimentary rocks
    "sc": 0.45,  # carbonate sedimentary rocks
    "py": 0.65,  # pyroclastics -- often weak, weathers fast
    "va": 0.35,  # acid volcanic rocks
    "vb": 0.40,  # basic volcanic rocks
    "vi": 0.40,  # intermediate volcanic rocks
    "pa": 0.20,  # acid plutonic rocks (e.g. granite) -- competent
    "pb": 0.25,  # basic plutonic rocks
    "pi": 0.25,  # intermediate plutonic rocks
    "mt": 0.50,  # metamorphic rocks -- highly variable, mid prior
    "ev": 0.70,  # evaporites -- soluble, dissolution/collapse-prone
    "wb": None,  # water bodies -- not applicable
    "ig": None,  # ice / glaciers -- not applicable
    "nd": None,  # no data
}


def lithology_class_to_susceptibility(glim_class: str) -> float | None:
    """Returns None for classes with no defined score (water/ice/no-data) or
    an unrecognized code, rather than guessing a mid-range default."""
    return LITHOLOGY_SUSCEPTIBILITY.get(glim_class.strip().lower())


async def _download_glim(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    # follow_redirects=True is required here (unlike copernicus_dem.py's
    # direct S3 URLs) -- GLIM_DOWNLOAD_URL is a handle.net DOI redirect, a
    # real 302 to the actual file, live-confirmed via the PANGAEA record.
    async with httpx.AsyncClient(timeout=300, follow_redirects=True) as client:
        async with client.stream("GET", GLIM_DOWNLOAD_URL) as resp:
            resp.raise_for_status()
            with open(dest, "wb") as f:
                async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)


def _find_raster_and_classnames(extract_dir: Path) -> tuple[Path, Path] | None:
    raster_matches = list(extract_dir.glob(GLIM_RASTER_FILENAME)) + list(
        extract_dir.glob(f"**/{GLIM_RASTER_FILENAME}")
    )
    classnames_matches = list(extract_dir.glob(GLIM_CLASSNAMES_FILENAME)) + list(
        extract_dir.glob(f"**/{GLIM_CLASSNAMES_FILENAME}")
    )
    if raster_matches and classnames_matches:
        return raster_matches[0], classnames_matches[0]
    return None


async def _ensure_glim_files() -> tuple[Path, Path]:
    settings = get_settings()
    cache_dir = Path(settings.data_dir) / "_glim_cache"
    zip_path = cache_dir / "glim_download.zip"
    extract_dir = cache_dir / "extracted"

    found = _find_raster_and_classnames(extract_dir) if extract_dir.exists() else None
    if found is None:
        if not zip_path.exists():
            await _download_glim(zip_path)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)
        found = _find_raster_and_classnames(extract_dir)

    if found is None:
        raise ValueError(
            f"GLiM archive at {zip_path} did not contain both '{GLIM_RASTER_FILENAME}' and "
            f"'{GLIM_CLASSNAMES_FILENAME}' after extraction -- inspect its real contents and update "
            f"_find_raster_and_classnames"
        )
    return found


def _load_classnames(classnames_path: Path) -> dict[int, str]:
    """Parses GLiM's `Classnames.txt` (semicolon-delimited, quoted-string CSV)
    into {grid integer value: 2-letter class code}."""
    with open(classnames_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";", quotechar='"')
        mapping = {}
        for row in reader:
            mapping[int(float(row[GLIM_CLASSNAMES_VALUE_FIELD]))] = row[GLIM_CLASSNAMES_CLASS_FIELD].strip().lower()
    return mapping


async def fetch_lithology_for_aoi(db: AsyncSession, aoi: AOI) -> LithologyMetric:
    raster_path, classnames_path = await _ensure_glim_files()
    classnames = _load_classnames(classnames_path)

    lat, lon = aoi_representative_point(aoi)
    with rasterio.open(raster_path) as src:
        nodata = src.nodata
        value = next(src.sample([(lon, lat)]))[0]
    if nodata is not None and value == nodata:
        raise ValueError(f"GLiM grid cell for AOI '{aoi.code}' representative point ({lat}, {lon}) is nodata")

    lithology_class = classnames.get(int(value))
    if lithology_class is None:
        raise KeyError(
            f"GLiM grid value {value!r} at AOI '{aoi.code}' representative point ({lat}, {lon}) has no "
            f"entry in {classnames_path} -- Classnames.txt format may have changed"
        )
    susceptibility_score = lithology_class_to_susceptibility(lithology_class)

    metric = LithologyMetric(
        aoi_id=aoi.id,
        lithology_class=lithology_class,
        susceptibility_score=susceptibility_score,
        source=SOURCE,
        source_provider=SOURCE_PROVIDER,
        fetched_at=datetime.now(timezone.utc),
    )
    db.add(metric)
    await db.commit()
    await db.refresh(metric)
    return metric


async def fetch_lithology_for_all_active_aois() -> dict[str, dict]:
    async def _one(db, aoi):
        metric = await fetch_lithology_for_aoi(db, aoi)
        return {
            "lithology_class": metric.lithology_class,
            "susceptibility_score": metric.susceptibility_score,
            "source": metric.source,
        }

    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        return await run_for_active_aois(db, "lithology", _one)
