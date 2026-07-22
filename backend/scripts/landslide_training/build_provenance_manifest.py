#!/usr/bin/env python
"""Builds a point-by-point provenance manifest for a training-row dataset:
for every point, which on-disk raw/intermediate artifacts under `./data`
back its factor values, and which real InSAR job (if any) supplied its
`insar_deformation` reading.

Exists because the tidy `{run_id}_rows.json` file only has final scalar
factor values -- it doesn't say *where* each one came from. The expensive,
slow-to-refetch raw data (per-point DEM/terrain rasters, real InSAR GAMMA
products) lives under `./data/`, keyed by AOI code / HyP3 job id, not by
`point_id`. This script reconstructs that missing join so a future
researcher (or a future recalibration run) can trace any row's factor value
back to its real source file without re-deriving the mapping by hand.

Two real joins:
  1. point_id -> raw DEM/terrain folder: a filesystem scan, not a DB query.
     The original full-extraction run's AOI rows (`--raw-data-run-id`,
     default `kkh172v1`) were purged from the DB by `cleanup.py`'s
     `purge_training_run` after that run finished -- confirmed live (0 AOI
     rows remain for that run_id) -- but `purge_training_run` only deletes
     DB rows, never the on-disk `./data/training_<run_id>_*/dem/glo30.tif`
     rasters it wrote, so the folders are still real and present. Each
     raster's own embedded geospatial bounds (real GeoTIFF metadata, not a
     guess) give a real centroid to match against each row's (lat, lon) --
     self-contained even if the DB that created it is long gone.
  2. point_id -> InSAR job: a real DB join (InSARDeformationMetric.aoi_id
     -> InSARJob) using the *patch* run's own AOI (`--patch-run-id`,
     default inferred from `--rows-path`'s filename; unlike the raw-data
     run, patch runs' AOI rows are never purged), replicating
     `backtest._historical_insar_deformation`'s exact bracket-then-
     nearest-within-tolerance selection -- a spatially-overlapping metric
     row outside the temporal tolerance is a real near-miss, not this
     row's actual source, and is reported separately so it isn't
     mislabeled as one.

Run via `docker compose exec -T backend python
scripts/landslide_training/build_provenance_manifest.py --rows-path ...`"""

import argparse
import asyncio
import json
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import rasterio
from sqlalchemy import select

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.insar import InSARDeformationMetric, InSARJob
from app.db.session import get_sessionmaker
from app.plugins.landslide_hazard_engine.backtest import INSAR_DATE_TOLERANCE_DAYS

DEFAULT_OUTPUT_DIR = Path(__file__).parent / "output"
DEFAULT_ROWS_PATH = DEFAULT_OUTPUT_DIR / "kkh172patch1_rows.json"
RAW_DATA_RUN_ID = "kkh172v1"
# ~330m at this latitude -- generous relative to the ~110m (0.001deg) a
# training AOI's own 500m radius could plausibly shift a raster's bounds
# centroid from the original point, tight relative to this region's real
# inter-point spacing (nearest COOLR events are typically >1km apart), so a
# match is both reliably found and never ambiguous between two points.
RAW_DATA_MATCH_TOLERANCE_DEG = 0.003


class RawDemFolder:
    __slots__ = ("path", "lat", "lon")

    def __init__(self, path: Path, lat: float, lon: float):
        self.path, self.lat, self.lon = path, lat, lon


def _scan_raw_dem_folders(data_dir: Path, run_id: str) -> list[RawDemFolder]:
    out = []
    for folder in sorted(data_dir.glob(f"training_{run_id}_*")):
        dem_path = folder / "dem" / "glo30.tif"
        if not dem_path.exists():
            continue
        with rasterio.open(dem_path) as src:
            b = src.bounds
            out.append(RawDemFolder(folder, (b.bottom + b.top) / 2, (b.left + b.right) / 2))
    return out


def _match_raw_dem(lat: float, lon: float, folders: list[RawDemFolder]) -> RawDemFolder | None:
    best, best_dist = None, RAW_DATA_MATCH_TOLERANCE_DEG
    for f in folders:
        dist = max(abs(f.lat - lat), abs(f.lon - lon))  # Chebyshev is enough at this tolerance scale
        if dist < best_dist:
            best, best_dist = f, dist
    return best


class AoiRow:
    __slots__ = ("code", "id", "lat", "lon")

    def __init__(self, code: str, aoi_id: uuid.UUID, lat: float, lon: float):
        self.code, self.id, self.lat, self.lon = code, aoi_id, lat, lon


async def _load_aoi_rows(db, run_id: str) -> list[AoiRow]:
    from geoalchemy2.shape import to_shape

    rows = (
        await db.execute(select(AOI.code, AOI.id, AOI.centroid).where(AOI.code.like(f"training_{run_id}_%")))
    ).all()
    out = []
    for code, aoi_id, centroid_wkb in rows:
        if centroid_wkb is None:
            continue
        pt = to_shape(centroid_wkb)
        out.append(AoiRow(code, aoi_id, pt.y, pt.x))
    return out


AOI_COORD_MATCH_TOLERANCE_DEG = 1e-6  # exact-match: DB AOI centroids are written directly from the row's own (lat, lon)


def _match_aoi(lat: float, lon: float, aoi_rows: list[AoiRow]) -> AoiRow | None:
    for entry in aoi_rows:
        if abs(entry.lat - lat) < AOI_COORD_MATCH_TOLERANCE_DEG and abs(entry.lon - lon) < AOI_COORD_MATCH_TOLERANCE_DEG:
            return entry
    return None


async def _load_insar_metrics_by_aoi_id(db) -> dict[uuid.UUID, list[tuple[InSARDeformationMetric, InSARJob]]]:
    rows = (
        await db.execute(
            select(InSARDeformationMetric, InSARJob).join(InSARJob, InSARDeformationMetric.insar_job_id == InSARJob.id)
        )
    ).all()
    out: dict[uuid.UUID, list[tuple[InSARDeformationMetric, InSARJob]]] = {}
    for metric, job in rows:
        out.setdefault(metric.aoi_id, []).append((metric, job))
    return out


def _distance_days(job: InSARJob, event_date: datetime) -> float:
    if job.reference_acquired_at <= event_date <= job.secondary_acquired_at:
        return 0.0
    if event_date < job.reference_acquired_at:
        return (job.reference_acquired_at - event_date).total_seconds() / 86400.0
    return (event_date - job.secondary_acquired_at).total_seconds() / 86400.0


def _select_insar_source(
    candidates: list[tuple[InSARDeformationMetric, InSARJob]], event_date: datetime
) -> tuple[tuple[InSARDeformationMetric, InSARJob] | None, tuple[InSARDeformationMetric, InSARJob, float] | None]:
    """Same selection as `_historical_insar_deformation`: nearest within
    `INSAR_DATE_TOLERANCE_DAYS`, bracket (distance 0) preferred, shortest
    baseline as tie-break. Returns (real_source_or_None,
    nearest_candidate_outside_tolerance_or_None) -- the second is populated
    only when the first is None and at least one spatially-overlapping job
    exists, so a near-miss is visible without being mislabeled as a source."""
    if not candidates:
        return None, None
    scored = [(m, j, _distance_days(j, event_date)) for m, j in candidates]
    scored.sort(key=lambda c: (c[2], c[1].temporal_baseline_days))
    best_metric, best_job, best_dist = scored[0]
    if best_dist <= INSAR_DATE_TOLERANCE_DAYS:
        return (best_metric, best_job), None
    return None, (best_metric, best_job, best_dist)


async def _load_insar_jobs(db) -> list[InSARJob]:
    return (await db.execute(select(InSARJob).where(InSARJob.status == "processed"))).scalars().all()


def _infer_patch_run_id(rows_path: Path) -> str:
    m = re.match(r"^(.+?)_rows$", rows_path.stem)
    return m.group(1) if m else rows_path.stem


async def build_manifest(rows_path: Path, data_dir: Path, raw_data_run_id: str, patch_run_id: str) -> dict:
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    raw_dem_folders = _scan_raw_dem_folders(data_dir, raw_data_run_id)

    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        patch_aois = await _load_aoi_rows(db, patch_run_id)
        metrics_by_aoi_id = await _load_insar_metrics_by_aoi_id(db)
        insar_jobs = await _load_insar_jobs(db)

    points_manifest = []
    n_with_raw_dem = 0
    n_with_traced_source = 0
    n_with_near_miss = 0
    for row in rows:
        raw_match = _match_raw_dem(row["lat"], row["lon"], raw_dem_folders)
        patch_match = _match_aoi(row["lat"], row["lon"], patch_aois)

        insar_source = None
        insar_near_miss = None
        event_date = datetime.fromisoformat(row["reference_date"]) if row.get("reference_date") else None
        if patch_match is not None and event_date is not None:
            candidates = metrics_by_aoi_id.get(patch_match.id, [])
            source, near_miss = _select_insar_source(candidates, event_date)
            if source is not None:
                metric, job = source
                insar_source = {
                    "hyp3_job_id": job.hyp3_job_id,
                    "product_folder": f"./data/insar/{job.hyp3_job_id}/extracted/",
                    "reference_acquired_at": job.reference_acquired_at.isoformat(),
                    "secondary_acquired_at": job.secondary_acquired_at.isoformat(),
                    "mean_los_displacement_mm": metric.mean_los_displacement_mm,
                    "coherence_mean": metric.coherence_mean,
                    "valid_pixel_fraction": metric.valid_pixel_fraction,
                }
                n_with_traced_source += 1
            if near_miss is not None:
                metric, job, dist_days = near_miss
                insar_near_miss = {
                    "hyp3_job_id": job.hyp3_job_id,
                    "distance_days_from_tolerance_window": round(dist_days - INSAR_DATE_TOLERANCE_DAYS, 1),
                    "mean_los_displacement_mm": metric.mean_los_displacement_mm,
                }
                n_with_near_miss += 1
        if raw_match is not None:
            n_with_raw_dem += 1

        points_manifest.append({
            "point_id": row["point_id"],
            "label": row["label"],
            "reference_date": row.get("reference_date"),
            "lat": row["lat"],
            "lon": row["lon"],
            "raw_dem_terrain_folder": f"./data/{raw_match.path.name}/" if raw_match else None,
            "insar_deformation_value": row.get("insar_deformation"),
            "insar_source": insar_source,
            "insar_near_miss_outside_tolerance": insar_near_miss,
        })

    jobs_manifest = [
        {
            "hyp3_job_id": j.hyp3_job_id,
            "reference_scene": j.reference_scene,
            "secondary_scene": j.secondary_scene,
            "reference_acquired_at": j.reference_acquired_at.isoformat(),
            "secondary_acquired_at": j.secondary_acquired_at.isoformat(),
            "temporal_baseline_days": j.temporal_baseline_days,
            "relative_orbit": j.relative_orbit,
            "flight_direction": j.flight_direction,
            "product_folder": f"./data/insar/{j.hyp3_job_id}/extracted/",
        }
        for j in sorted(insar_jobs, key=lambda j: j.reference_acquired_at)
    ]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_rows_path": str(rows_path),
        "raw_data_run_id": raw_data_run_id,
        "raw_data_run_id_note": (
            f"'{raw_data_run_id}' AOI rows no longer exist in the DB (purged by cleanup.py after that run) -- "
            "raw_dem_terrain_folder is matched via each folder's own raster bounds, not a DB lookup."
        ),
        "patch_run_id": patch_run_id,
        "n_points": len(rows),
        "n_raw_dem_folders_found_on_disk": len(raw_dem_folders),
        "n_points_with_raw_dem_terrain_folder": n_with_raw_dem,
        "n_points_with_real_insar_deformation": sum(1 for r in rows if r.get("insar_deformation") is not None),
        "n_points_with_traced_insar_source": n_with_traced_source,
        "n_points_with_insar_near_miss": n_with_near_miss,
        "n_processed_insar_jobs": len(insar_jobs),
        "points": points_manifest,
        "insar_jobs": jobs_manifest,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows-path", type=Path, default=DEFAULT_ROWS_PATH)
    p.add_argument("--raw-data-run-id", default=RAW_DATA_RUN_ID)
    p.add_argument("--patch-run-id", default=None, help="defaults to inferring from --rows-path's filename")
    p.add_argument("--output-path", type=Path, default=None, help="defaults to <patch-run-id>_provenance.json")
    return p.parse_args()


async def main() -> None:
    args = parse_args()
    patch_run_id = args.patch_run_id or _infer_patch_run_id(args.rows_path)
    output_path = args.output_path or args.rows_path.parent / f"{patch_run_id}_provenance.json"
    manifest = await build_manifest(args.rows_path, Path(get_settings().data_dir), args.raw_data_run_id, patch_run_id)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {output_path}")
    print(f"  {manifest['n_raw_dem_folders_found_on_disk']} raw DEM/terrain folders found on disk for run '{args.raw_data_run_id}'")
    print(f"  {manifest['n_points_with_raw_dem_terrain_folder']}/{manifest['n_points']} points matched to a raw DEM/terrain folder")
    print(f"  {manifest['n_points_with_real_insar_deformation']}/{manifest['n_points']} points have a real insar_deformation value")
    print(f"  {manifest['n_points_with_traced_insar_source']}/{manifest['n_points']} points have a traced InSAR source job")
    print(f"  {manifest['n_points_with_insar_near_miss']}/{manifest['n_points']} points have a spatially-overlapping job outside the temporal tolerance")
    print(f"  {manifest['n_processed_insar_jobs']} processed InSAR jobs indexed")


if __name__ == "__main__":
    asyncio.run(main())
