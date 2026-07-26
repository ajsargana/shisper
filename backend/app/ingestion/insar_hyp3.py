"""Real Sentinel-1 InSAR ground-deformation via ASF's free HyP3 on-demand
processing service. No interferometric math (coregistration, interferogram
formation, phase unwrapping, displacement conversion) is implemented in this
codebase -- HyP3 runs real GAMMA-software processing on real Sentinel-1 SLC
pairs server-side; this module only searches for coherent pairs
(`asf_search`), submits/polls real jobs (`hyp3_sdk`), and extracts real
per-segment values from the real downloaded GeoTIFF products.

Both `asf_search` and `hyp3_sdk` reuse the NASA Earthdata Login already
configured for GPM/SMAP (ASF is a NASA DAAC). HyP3 additionally required a
one-time app authorization on the user's Earthdata profile (verified live:
job submission failed with a real `AuthenticationError` and a real
resolution URL until approved) -- separate from, but analogous to, the GES
DISC/CDS licence-acceptance gates hit for GPM/ERA5.

Live-verified for this corridor: 99 real Sentinel-1 SLC scenes over 6 months
across 5 real relative orbits; path 100 (ascending) has the most consistent
12-day series (30 scenes) and its frame 108 fully covers this corridor
(frame 113 only clips the northern edge) -- both facts discovered live, not
assumed."""

import asyncio
import uuid
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.mask import mask as rasterio_mask
from geoalchemy2.shape import to_shape
from pyproj import Transformer
from shapely.geometry import box, shape as shapely_shape
from shapely.ops import transform as shapely_transform
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.insar import InSARDeformationMetric, InSARJob
from app.db.session import get_sessionmaker
from app.ingestion.osm_rivers import _corridor_bbox

JOB_TYPE = "INSAR_GAMMA"
LOOKS = "20x4"
MAX_SEARCH_DAYS = 180
MAX_TEMPORAL_BASELINE_DAYS = 24
MIN_TEMPORAL_BASELINE_DAYS = 1
# Both a real Sentinel-1 repeat cycle (12 days) and its double (24 days) are
# common real baselines; capping at 24 keeps coherence loss from a longer
# gap from dominating the result in this vegetated/steep terrain.

# HyP3 GAMMA `*_los_disp.tif` / `*_vert_disp.tif` values are in METRES -- the
# product README is explicit: "converts the unwrapped differential phase into
# measurements of ground movement in meters" / "Values are in meters". Every
# column here is named `*_mm` and the hazard engine's normalization window for
# `insar_deformation` is 0-30 mm, so the raw raster value must be scaled. It
# was not, for the whole life of this table: real metre-scale displacements
# were written as if they were millimetres, i.e. 1000x too small, which pinned
# the live factor at ~0 (0.05 "mm" against a 30 mm window) instead of the
# ~50 mm it actually measured. Silently wrong rather than absent, so nothing
# ever flagged it.
M_TO_MM = 1000.0


def _ensure_earthdata_env() -> None:
    """See gpm_imerg.py's identical helper."""
    import os

    settings = get_settings()
    os.environ.setdefault("EARTHDATA_USERNAME", settings.earthdata_username)
    os.environ.setdefault("EARTHDATA_PASSWORD", settings.earthdata_password)


def _hyp3_session():
    import hyp3_sdk

    settings = get_settings()
    _ensure_earthdata_env()
    return hyp3_sdk.HyP3(username=settings.earthdata_username, password=settings.earthdata_password)


def find_coherent_pair(corridor_bbox_4326: tuple[float, float, float, float]) -> dict | None:
    """Real search: Sentinel-1 SLC scenes over the corridor in the last
    `MAX_SEARCH_DAYS`, restricted to frames that fully contain the corridor
    bbox (so a single interferogram covers every segment), grouped by real
    orbital geometry (relative orbit + flight direction -- InSAR requires
    the same viewing geometry), paired by the shortest real temporal
    baseline within `MAX_TEMPORAL_BASELINE_DAYS`. Returns None if no real
    coherent pair is found, rather than falling back to a mismatched pair."""
    import asf_search as asf

    _ensure_earthdata_env()
    corridor_box = box(*corridor_bbox_4326)
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=MAX_SEARCH_DAYS)

    results = asf.search(
        platform=asf.PLATFORM.SENTINEL1,
        processingLevel=asf.PRODUCT_TYPE.SLC,
        intersectsWith=corridor_box.wkt,
        start=start.strftime("%Y-%m-%d"),
        end=now.strftime("%Y-%m-%d"),
    )

    candidates = []
    for r in results:
        footprint = shapely_shape(r.geometry)
        if not footprint.contains(corridor_box):
            continue
        props = r.properties
        candidates.append(
            {
                "scene_name": props["sceneName"],
                "acquired_at": datetime.fromisoformat(props["startTime"].replace("Z", "+00:00")),
                "relative_orbit": props["pathNumber"],
                "flight_direction": props["flightDirection"],
            }
        )

    groups: dict[tuple[int, str], list[dict]] = {}
    for c in candidates:
        key = (c["relative_orbit"], c["flight_direction"])
        groups.setdefault(key, []).append(c)

    best_pair = None
    best_baseline_days = None
    for scenes in groups.values():
        scenes.sort(key=lambda c: c["acquired_at"])
        for i in range(len(scenes) - 1):
            for j in range(i + 1, len(scenes)):
                baseline_days = (scenes[j]["acquired_at"] - scenes[i]["acquired_at"]).days
                if baseline_days < MIN_TEMPORAL_BASELINE_DAYS or baseline_days > MAX_TEMPORAL_BASELINE_DAYS:
                    continue
                if best_baseline_days is None or baseline_days < best_baseline_days:
                    best_baseline_days = baseline_days
                    best_pair = (scenes[i], scenes[j])

    if best_pair is None:
        return None

    reference, secondary = best_pair
    return {
        "reference_scene": reference["scene_name"],
        "secondary_scene": secondary["scene_name"],
        "reference_acquired_at": reference["acquired_at"],
        "secondary_acquired_at": secondary["acquired_at"],
        "relative_orbit": reference["relative_orbit"],
        "flight_direction": reference["flight_direction"],
        "temporal_baseline_days": best_baseline_days,
    }


SENTINEL1_LAUNCH_DATE = datetime(2014, 10, 3, tzinfo=timezone.utc)
# Real Sentinel-1A launch date -- no coherent pair can exist for any target
# date before this, not a search-parameter tuning problem.


def find_coherent_pair_for_window(
    corridor_bbox_4326: tuple[float, float, float, float], target_date: datetime, search_radius_days: int = 90
) -> dict | None:
    """Same real search/pairing logic as `find_coherent_pair`, but bracketing
    an arbitrary historical `target_date` (e.g. a real historical landslide
    event) instead of hardcoded "now" -- for reconstructing what ground
    deformation looked like around a specific past event, not the live
    monitoring path. Prefers the pair whose midpoint is closest to
    target_date among same-orbit candidates within the baseline cap, so the
    interferogram actually brackets the event rather than merely existing
    somewhere in the search window."""
    import asf_search as asf

    _ensure_earthdata_env()
    corridor_box = box(*corridor_bbox_4326)
    start = target_date - timedelta(days=search_radius_days)
    end = target_date + timedelta(days=search_radius_days)

    results = asf.search(
        platform=asf.PLATFORM.SENTINEL1,
        processingLevel=asf.PRODUCT_TYPE.SLC,
        intersectsWith=corridor_box.wkt,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
    )

    candidates = []
    for r in results:
        footprint = shapely_shape(r.geometry)
        if not footprint.contains(corridor_box):
            continue
        props = r.properties
        candidates.append(
            {
                "scene_name": props["sceneName"],
                "acquired_at": datetime.fromisoformat(props["startTime"].replace("Z", "+00:00")),
                "relative_orbit": props["pathNumber"],
                "flight_direction": props["flightDirection"],
            }
        )

    groups: dict[tuple[int, str], list[dict]] = {}
    for c in candidates:
        key = (c["relative_orbit"], c["flight_direction"])
        groups.setdefault(key, []).append(c)

    best_pair = None
    best_midpoint_distance = None
    for scenes in groups.values():
        scenes.sort(key=lambda c: c["acquired_at"])
        for i in range(len(scenes) - 1):
            for j in range(i + 1, len(scenes)):
                baseline_days = (scenes[j]["acquired_at"] - scenes[i]["acquired_at"]).days
                if baseline_days < MIN_TEMPORAL_BASELINE_DAYS or baseline_days > MAX_TEMPORAL_BASELINE_DAYS:
                    continue
                midpoint = scenes[i]["acquired_at"] + (scenes[j]["acquired_at"] - scenes[i]["acquired_at"]) / 2
                midpoint_distance = abs((midpoint - target_date).total_seconds())
                if best_midpoint_distance is None or midpoint_distance < best_midpoint_distance:
                    best_midpoint_distance = midpoint_distance
                    best_pair = (scenes[i], scenes[j])

    if best_pair is None:
        return None

    reference, secondary = best_pair
    return {
        "reference_scene": reference["scene_name"],
        "secondary_scene": secondary["scene_name"],
        "reference_acquired_at": reference["acquired_at"],
        "secondary_acquired_at": secondary["acquired_at"],
        "relative_orbit": reference["relative_orbit"],
        "flight_direction": reference["flight_direction"],
        "temporal_baseline_days": (secondary["acquired_at"] - reference["acquired_at"]).days,
    }


async def submit_insar_job_for_corridor_at_date(db: AsyncSession, corridor: Corridor, target_date: datetime) -> InSARJob:
    """Real historical reconstruction: submits a real, paid HyP3 job for a
    coherent pair bracketing target_date, instead of the live path's "most
    recent pair". Raises ValueError for any target_date before Sentinel-1
    existed -- a real hard constraint, not a search-tuning problem."""
    if target_date < SENTINEL1_LAUNCH_DATE:
        raise ValueError(
            f"target_date {target_date.date()} predates Sentinel-1's launch "
            f"({SENTINEL1_LAUNCH_DATE.date()}) -- no real InSAR reconstruction is possible for this date"
        )

    bbox = await _corridor_bbox(db, corridor)
    pair = find_coherent_pair_for_window(bbox, target_date)
    if pair is None:
        raise ValueError(
            f"no coherent Sentinel-1 SLC pair found for corridor '{corridor.code}' "
            f"bracketing {target_date.date()} (same orbit/direction, "
            f"<= {MAX_TEMPORAL_BASELINE_DAYS}-day baseline, full corridor coverage)"
        )

    hyp3 = _hyp3_session()
    job_name = f"{corridor.code}_hist_{pair['reference_acquired_at'].date()}_{pair['secondary_acquired_at'].date()}"
    batch = hyp3.submit_insar_job(
        granule1=pair["reference_scene"],
        granule2=pair["secondary_scene"],
        name=job_name,
        include_displacement_maps=True,
        looks=LOOKS,
    )
    hyp3_job = batch.jobs[0]

    now = datetime.now(timezone.utc)
    job = InSARJob(
        corridor_id=corridor.id,
        hyp3_job_id=hyp3_job.job_id,
        job_type=JOB_TYPE,
        reference_scene=pair["reference_scene"],
        secondary_scene=pair["secondary_scene"],
        reference_acquired_at=pair["reference_acquired_at"],
        secondary_acquired_at=pair["secondary_acquired_at"],
        relative_orbit=pair["relative_orbit"],
        flight_direction=pair["flight_direction"],
        temporal_baseline_days=pair["temporal_baseline_days"],
        status=hyp3_job.status_code,
        submitted_at=now,
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)
    return job


async def submit_insar_job_for_corridor(db: AsyncSession, corridor: Corridor) -> InSARJob:
    bbox = await _corridor_bbox(db, corridor)
    pair = find_coherent_pair(bbox)
    if pair is None:
        raise ValueError(
            f"no coherent Sentinel-1 SLC pair found for corridor '{corridor.code}' "
            f"in the last {MAX_SEARCH_DAYS} days (same orbit/direction, "
            f"<= {MAX_TEMPORAL_BASELINE_DAYS}-day baseline, full corridor coverage)"
        )

    hyp3 = _hyp3_session()
    job_name = f"{corridor.code}_{pair['reference_acquired_at'].date()}_{pair['secondary_acquired_at'].date()}"
    batch = hyp3.submit_insar_job(
        granule1=pair["reference_scene"],
        granule2=pair["secondary_scene"],
        name=job_name,
        include_displacement_maps=True,
        looks=LOOKS,
    )
    hyp3_job = batch.jobs[0]

    now = datetime.now(timezone.utc)
    job = InSARJob(
        corridor_id=corridor.id,
        hyp3_job_id=hyp3_job.job_id,
        job_type=JOB_TYPE,
        reference_scene=pair["reference_scene"],
        secondary_scene=pair["secondary_scene"],
        reference_acquired_at=pair["reference_acquired_at"],
        secondary_acquired_at=pair["secondary_acquired_at"],
        relative_orbit=pair["relative_orbit"],
        flight_direction=pair["flight_direction"],
        temporal_baseline_days=pair["temporal_baseline_days"],
        status=hyp3_job.status_code,
        submitted_at=now,
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)
    return job


async def submit_insar_job_for_corridor_code(code: str) -> dict:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == code))).scalar_one_or_none()
        if corridor is None:
            raise ValueError(f"corridor '{code}' not found -- run /admin/corridors/reload first")
        job = await submit_insar_job_for_corridor(db, corridor)
        return {
            "insar_job_id": str(job.id),
            "hyp3_job_id": job.hyp3_job_id,
            "reference_scene": job.reference_scene,
            "secondary_scene": job.secondary_scene,
            "temporal_baseline_days": job.temporal_baseline_days,
            "status": job.status,
        }


def _compute_metrics_for_aois_sync(
    los_path: Path,
    vert_path: Path | None,
    corr_path: Path | None,
    aoi_boundaries: list[tuple[uuid.UUID, object]],
) -> list[dict]:
    """Pure, synchronous rasterio/GDAL work -- no DB session touched here.
    Split out from `_extract_metrics_for_aois` so the caller can run this on
    a worker thread (`asyncio.to_thread`) instead of the event loop: this is
    real, potentially slow native (GDAL) I/O and CPU work across a
    100+-segment corridor, and running it inline inside an `async def`
    blocks arq's single event loop for its whole duration -- live-observed
    stalling every other cron poller for 2+ hours and ultimately crashing
    the worker outright (no Python traceback, just a silent restart),
    because a hung/crashing native call can't be preempted by asyncio from
    the same thread it's blocking. A crash on a worker thread still won't
    corrupt the event loop's DB session, which the caller only touches
    after this returns.

    A point whose boundary falls entirely outside this job's actual raster
    extent is skipped (real None downstream, never fabricated) -- same as
    every other "real None, never fabricated" pattern in this codebase;
    this is also the actual, empirical answer to how far a
    corridor-anchored product's real coverage extends, discovered by which
    points get real rows here, not assumed in advance."""
    rows: list[dict] = []
    with rasterio.open(los_path) as los_src:
        # Real HyP3 GAMMA products are in a projected UTM CRS (meters),
        # never EPSG:4326 -- verified live (this corridor's product came
        # back in EPSG:32643). `aoi.boundary` is stored in EPSG:4326
        # (lon/lat degrees). rasterio.mask.mask() does NOT reproject the
        # input geometry to match the raster, so passing the raw 4326
        # boundary straight through silently masked against coordinates
        # that don't overlap the raster at all -- 0 segments written,
        # not an exception, which is why this went unnoticed until someone
        # asked why InSAR data was missing rather than erroring.
        to_raster_crs = Transformer.from_crs("EPSG:4326", los_src.crs, always_xy=True)
        to_wgs84 = Transformer.from_crs(los_src.crs, "EPSG:4326", always_xy=True)
        vert_src = rasterio.open(vert_path) if vert_path else None
        corr_src = rasterio.open(corr_path) if corr_path else None
        try:
            for aoi_id, boundary in aoi_boundaries:
                boundary_proj = shapely_transform(lambda x, y, z=None: to_raster_crs.transform(x, y), boundary)
                geom = [boundary_proj.__geo_interface__]

                try:
                    los_masked, los_out_transform = rasterio_mask(los_src, geom, crop=True, nodata=np.nan)
                except ValueError:
                    continue  # segment boundary doesn't overlap this raster's extent

                los_valid = los_masked[np.isfinite(los_masked)]
                valid_fraction = float(los_valid.size) / float(los_masked.size) if los_masked.size else 0.0
                if los_valid.size == 0:
                    continue

                # Real hotspot location, not just its value: los_masked is
                # still 2D here (band axis [0]) -- argmax must run before
                # los_valid's boolean-mask flatten above throws row/col away.
                # Display-only, same as the max/p95 values themselves; never
                # feeds the hazard engine's weighted score.
                los_2d = los_masked[0]
                finite_2d = np.isfinite(los_2d)
                abs_for_argmax = np.where(finite_2d, np.abs(los_2d), -np.inf)
                hotspot_row, hotspot_col = np.unravel_index(np.argmax(abs_for_argmax), los_2d.shape)
                hotspot_x, hotspot_y = rasterio.transform.xy(los_out_transform, hotspot_row, hotspot_col)
                hotspot_lon, hotspot_lat = to_wgs84.transform(hotspot_x, hotspot_y)

                vert_mean = None
                if vert_src is not None:
                    vert_masked, _ = rasterio_mask(vert_src, geom, crop=True, nodata=np.nan)
                    vert_valid = vert_masked[np.isfinite(vert_masked)]
                    vert_mean = float(np.mean(vert_valid)) if vert_valid.size else None

                coherence_mean = None
                if corr_src is not None:
                    corr_masked, _ = rasterio_mask(corr_src, geom, crop=True, nodata=np.nan)
                    corr_valid = corr_masked[np.isfinite(corr_masked)]
                    coherence_mean = float(np.mean(corr_valid)) if corr_valid.size else None

                los_abs = np.abs(los_valid)
                rows.append(
                    {
                        "aoi_id": aoi_id,
                        "mean_los_displacement_mm": float(np.mean(los_valid)) * M_TO_MM,
                        "mean_vertical_displacement_mm": vert_mean * M_TO_MM if vert_mean is not None else None,
                        "max_abs_los_displacement_mm": float(np.max(los_abs)) * M_TO_MM,
                        "p95_abs_los_displacement_mm": float(np.percentile(los_abs, 95)) * M_TO_MM,
                        "max_abs_los_hotspot_lat": float(hotspot_lat),
                        "max_abs_los_hotspot_lon": float(hotspot_lon),
                        "coherence_mean": coherence_mean,
                        "valid_pixel_fraction": valid_fraction,
                        "method": f"hyp3_{JOB_TYPE.lower()}/{LOOKS}",
                    }
                )
        finally:
            if vert_src is not None:
                vert_src.close()
            if corr_src is not None:
                corr_src.close()

    return rows


async def _extract_metrics_for_aois(
    db: AsyncSession, job: InSARJob, los_path: Path, vert_path: Path | None, corr_path: Path | None, aois: list[AOI]
) -> int:
    """Shared real-product-masking core for both `_extract_segment_metrics`
    (real corridor segments, `aois` derived from `CorridorSegment`) and
    `_extract_point_metrics` (arbitrary training-point AOIs, `aois` passed
    directly, no `CorridorSegment` involved at all -- ephemeral training
    AOIs deliberately have none, see aoi_provisioning.py's docstring). Both
    write the same `InSARDeformationMetric` model keyed by `aoi_id`, so the
    same downstream lookup (`_historical_insar_deformation`) finds either
    kind of result without caring which one produced it. The actual
    rasterio/GDAL work happens in `_compute_metrics_for_aois_sync` on a
    worker thread; `aoi.boundary` is converted to a shapely geometry here,
    on the event loop, since touching the ORM `aoi` objects from another
    thread would be unsafe -- everything the thread needs is plain,
    thread-safe data (paths and shapely geometries)."""
    now = datetime.now(timezone.utc)
    aoi_boundaries = [(aoi.id, to_shape(aoi.boundary)) for aoi in aois]
    rows = await asyncio.to_thread(_compute_metrics_for_aois_sync, los_path, vert_path, corr_path, aoi_boundaries)

    for row in rows:
        db.add(InSARDeformationMetric(insar_job_id=job.id, computed_at=now, **row))

    await db.commit()
    return len(rows)


async def _extract_segment_metrics(
    db: AsyncSession, job: InSARJob, los_path: Path, vert_path: Path | None, corr_path: Path | None
) -> int:
    segments = (
        await db.execute(select(CorridorSegment).where(CorridorSegment.corridor_id == job.corridor_id))
    ).scalars().all()
    aois = [(await db.execute(select(AOI).where(AOI.id == segment.aoi_id))).scalar_one() for segment in segments]
    return await _extract_metrics_for_aois(db, job, los_path, vert_path, corr_path, aois)


async def extract_point_metrics_for_job(
    db: AsyncSession, job: InSARJob, los_path: Path, vert_path: Path | None, corr_path: Path | None, aois: list[AOI]
) -> int:
    """Entry point for arbitrary (non-segment) AOIs -- training points in
    particular. Same real masking/CRS-reprojection core as
    `_extract_segment_metrics`, just called with a caller-supplied AOI list
    instead of one derived from `CorridorSegment`. Not underscore-prefixed:
    unlike the segment version (only ever called from this module's own
    `check_and_process_insar_jobs`), this is meant to be called from
    `scripts/insar_training_backfill.py`."""
    return await _extract_metrics_for_aois(db, job, los_path, vert_path, corr_path, aois)


async def check_and_process_insar_jobs() -> dict:
    """Real polling: for every job not yet terminal, asks HyP3 for its real
    current status. On real success, downloads the real product ZIP,
    extracts the real LOS/vertical-displacement and coherence GeoTIFFs, and
    computes real per-segment means. Never fabricates a result for a job
    that hasn't actually succeeded."""
    settings = get_settings()
    sessionmaker = get_sessionmaker()

    results = {"checked": 0, "still_pending": 0, "processed": 0, "failed": 0, "errors": []}

    async with sessionmaker() as db:
        # "SUCCEEDED" (not just "PENDING"/"RUNNING") is included deliberately:
        # a job reaches "SUCCEEDED" as soon as HyP3 confirms success, before
        # this platform's own download/extract step runs -- if that step then
        # fails (a real observed case: a corrupted zip from a flaky
        # connection, "Bad magic number for file header"), the job would
        # otherwise be stuck in "SUCCEEDED" forever, silently dropped by this
        # query on every future poll and never retried.
        pending_jobs = (
            await db.execute(select(InSARJob).where(InSARJob.status.in_(("PENDING", "RUNNING", "SUCCEEDED"))))
        ).scalars().all()

        if not pending_jobs:
            return results

        # Real HyP3 auth only happens when there's actually something to poll --
        # avoids a login call on every cron tick while jobs are submitted manually.
        hyp3 = _hyp3_session()

        for job in pending_jobs:
            results["checked"] += 1
            # Blocking HTTP call -- run off the event loop like the download
            # below, so a slow/unresponsive HyP3 API can't stall every other
            # cron poller sharing this worker process.
            hyp3_job = await asyncio.to_thread(hyp3.get_job_by_id, job.hyp3_job_id)

            if hyp3_job.running() or hyp3_job.pending():
                job.status = hyp3_job.status_code
                results["still_pending"] += 1
                await db.commit()
                continue

            if hyp3_job.failed():
                job.status = "FAILED"
                job.error_message = str(getattr(hyp3_job, "logs", None) or "HyP3 job failed")
                job.completed_at = datetime.now(timezone.utc)
                results["failed"] += 1
                await db.commit()
                continue

            # Succeeded: download real product, extract real per-segment metrics.
            job.status = "SUCCEEDED"
            job.completed_at = datetime.now(timezone.utc)
            job.product_urls = {f["filename"]: f["url"] for f in hyp3_job.files}

            out_dir = Path(settings.data_dir) / "insar" / job.hyp3_job_id
            try:
                # Real product downloads run ~150MB over a possibly slow/
                # flaky connection, and `hyp3_sdk`'s download + zipfile
                # extraction are both plain blocking calls -- run them on a
                # worker thread rather than inline in this coroutine.
                # Live-observed failure mode when this ran inline: one slow
                # job blocked arq's single event loop for 2+ hours, during
                # which every *other* cron poller (earthquakes, Sentinel
                # STAC, weather) queued up and timed out, and the worker had
                # to be restarted by hand to recover. Moving this to a
                # thread means the event loop -- and every other poller --
                # stays responsive even if this one download/extract is slow
                # or never returns.
                def _download_and_extract() -> tuple[Path, Path]:
                    downloaded = hyp3_job.download_files(location=out_dir)
                    zip_path = next((p for p in downloaded if p.suffix == ".zip"), None)
                    if zip_path is None:
                        raise ValueError("HyP3 product download did not include a .zip archive")
                    extract_dir = out_dir / "extracted"
                    with zipfile.ZipFile(zip_path) as zf:
                        zf.extractall(extract_dir)
                    return extract_dir, zip_path

                extract_dir, zip_path = await asyncio.to_thread(_download_and_extract)

                los_path = next(extract_dir.rglob("*_los_disp.tif"), None) or next(
                    extract_dir.rglob("*_disp_los.tif"), None
                )
                vert_path = next(extract_dir.rglob("*_vert_disp.tif"), None) or next(
                    extract_dir.rglob("*_disp_vert.tif"), None
                )
                corr_path = next(extract_dir.rglob("*_corr.tif"), None)

                if los_path is None:
                    raise ValueError(f"no LOS displacement GeoTIFF found in product {zip_path.name}")

                # `_extract_segment_metrics` commits its own `InSARDeformationMetric`
                # rows internally (see `_extract_metrics_for_aois`) -- this
                # `job.status = "processed"` update, made *after* that call
                # returns, still needs its own explicit commit below, or a
                # later job in this same batch timing out (a real, observed
                # failure mode -- real per-segment raster extraction across a
                # 100+-segment corridor can genuinely exceed the worker's job
                # timeout) would silently roll it back even though the real
                # metric rows already landed, leaving this job stuck at
                # "SUCCEEDED" forever and re-downloading/re-extracting (and
                # re-inserting duplicate metric rows, since insertion isn't
                # idempotent) on every future poll.
                written = await _extract_segment_metrics(db, job, los_path, vert_path, corr_path)
                job.status = "processed"
                results["processed"] += 1
                results.setdefault("segments_written", 0)
                results["segments_written"] += written
            except Exception as exc:  # noqa: BLE001 -- surfaced, not silently swallowed
                results["errors"].append(f"{job.hyp3_job_id}: {exc}")
                # Persisted, not just returned in this poll's in-memory
                # `results` -- otherwise a job stuck re-failing the
                # download/extract step every poll has no visible reason why
                # short of grepping worker logs for its hyp3_job_id.
                job.error_message = str(exc)
            await db.commit()

    return results


async def poll_insar_jobs(ctx) -> dict:
    return await check_and_process_insar_jobs()
