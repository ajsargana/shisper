#!/usr/bin/env python
"""Patches an existing training-row dataset's `freeze_thaw_frequency` (now
active-layer thaw depth, see hydrology_analysis.core) and `insar_deformation`
without re-running the expensive full extraction pipeline
(train_landslide_weights.py) for the other 18 factors, which don't depend
on either change. Loads a source `{source_run_id}_rows.json`
(e.g. kkh172v1, already on disk), recomputes just those two factors per
point, and re-fits the model on the patched set.

Two real passes for the thaw-depth factor specifically -- not one -- because
a real, anchored soil-moisture-proxy scale (see hydrology_analysis
.soil_moisture_proxy) needs every point's data gathered first:

  Pass 1 (gather): for each point, fetch real ERA5 thawing index + real
    SoilGrids texture/bulk density (both idempotent/cached, cheap on a
    resume or if pass 2 needs them again) and compute the raw proxy index,
    using the disclosed DEFAULT_PROXY_SCALE as a placeholder.
  Anchor: fit a real (slope, intercept) scale from every point with BOTH a
    real SMAP reading and a computable proxy index in this run
    (`fit_proxy_to_smap`) -- falls back to the default scale if fewer than
    2 real pairs (or no variance among them) exist.
  Pass 2 (finalize): recompute using the anchored scale -- ERA5/SoilGrids
    calls are cache/idempotency hits by this point, so this is fast, not a
    second real-cost pass.

InSAR extraction runs once per already-`processed` InSARJob for the
corridor, against every point's AOI from this run at once (mirrors
`check_and_process_insar_jobs`'s segment-based extraction, just for
arbitrary points -- see `insar_hyp3.extract_point_metrics_for_job`). Run
`insar_training_backfill.py --submit-remaining` and wait for those jobs to
reach 'processed' BEFORE running this script for real InSAR coverage --
though running with zero processed jobs is safe too, every point just gets
a real None for insar_deformation, same as before.

Checkpointed the same way as train_landslide_weights.py: each point's
gathered data (pass 1) and finalized row (pass 2) are appended to their own
JSONL files immediately as they complete -- --run-id lets a killed/
interrupted run resume either pass without redoing completed points."""

import argparse
import asyncio
import json
import logging
import sys
import uuid
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.insar import InSARJob
from app.db.session import get_sessionmaker
from app.ingestion.insar_hyp3 import extract_point_metrics_for_job
from app.plugins.hydrology_analysis.soil_moisture_proxy import fit_proxy_to_smap
from app.plugins.landslide_hazard_engine.backtest import (
    DEFAULT_PROXY_SCALE,
    _historical_insar_deformation,
    _historical_slope_stability_factor,
    _historical_thaw_depth,
)
from scripts.landslide_training.aoi_provisioning import create_training_aoi
from scripts.landslide_training.fit_model import run_training
from scripts.landslide_training.report import write_report

logger = logging.getLogger("patch_landslide_training_rows")

DEFAULT_OUTPUT_DIR = Path(__file__).parent / "landslide_training" / "output"
DEFAULT_SOURCE_ROWS_PATH = DEFAULT_OUTPUT_DIR / "kkh172v1_rows.json"


def _checkpoint_path(output_dir: Path, run_id: str, stage: str) -> Path:
    return output_dir / f"{run_id}_{stage}.jsonl"


def _load_checkpoint(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        entries[entry["point_id"]] = entry
    return entries


async def _gather_one_point(
    sessionmaker, semaphore: asyncio.Semaphore, run_id: str, index: int, row: dict,
    checkpoint_path: Path, checkpoint_lock: asyncio.Lock, progress: list[int], total: int,
) -> dict:
    async with semaphore:
        reference_date = datetime.fromisoformat(row["reference_date"]) if row.get("reference_date") else None
        real_soil_moisture = row.get("soil_moisture")
        proxy_index = None
        if reference_date is not None:
            async with sessionmaker() as db:
                aoi = await create_training_aoi(db, run_id, row["label"], index, row["lat"], row["lon"])
                rainfall = {"rainfall_7d": row.get("rainfall_7d"), "monthly_rainfall_anomaly": row.get("monthly_rainfall_anomaly")}
                try:
                    _depth, _source, proxy_index = await _historical_thaw_depth(
                        db, aoi, row["lat"], row["lon"], reference_date, rainfall, real_soil_moisture, proxy_scale=None,
                    )
                except Exception:  # noqa: BLE001 -- one point's gather failure shouldn't abort the whole run
                    logger.warning("gather failed for %s", row["point_id"], exc_info=True)

        entry = {"point_id": row["point_id"], "real_soil_moisture": real_soil_moisture, "proxy_index": proxy_index}
        async with checkpoint_lock:
            with checkpoint_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
                f.flush()
        progress[0] += 1
        logger.info("gathered %d/%d: %s", progress[0], total, row["point_id"])
        return entry


async def _finalize_one_point(
    sessionmaker, semaphore: asyncio.Semaphore, run_id: str, index: int, row: dict,
    proxy_scale: tuple[float, float], checkpoint_path: Path, checkpoint_lock: asyncio.Lock,
    progress: list[int], total: int,
) -> dict:
    async with semaphore:
        patched = dict(row)
        reference_date = datetime.fromisoformat(row["reference_date"]) if row.get("reference_date") else None
        if reference_date is not None:
            async with sessionmaker() as db:
                aoi = await create_training_aoi(db, run_id, row["label"], index, row["lat"], row["lon"])
                rainfall = {"rainfall_7d": row.get("rainfall_7d"), "monthly_rainfall_anomaly": row.get("monthly_rainfall_anomaly")}
                real_soil_moisture = row.get("soil_moisture")
                try:
                    depth, source, _proxy_index = await _historical_thaw_depth(
                        db, aoi, row["lat"], row["lon"], reference_date, rainfall, real_soil_moisture, proxy_scale=proxy_scale,
                    )
                except Exception:  # noqa: BLE001 -- one point's finalize failure shouldn't abort the whole run
                    logger.warning("finalize (thaw depth) failed for %s", row["point_id"], exc_info=True)
                    depth, source = None, "tier2_not_built"
                try:
                    insar_value = await _historical_insar_deformation(db, aoi.id, reference_date)
                except Exception:  # noqa: BLE001
                    logger.warning("finalize (insar lookup) failed for %s", row["point_id"], exc_info=True)
                    insar_value = None
                try:
                    stability_fs, stability_source = await _historical_slope_stability_factor(
                        db, aoi, row.get("slope"), depth, real_soil_moisture,
                    )
                except Exception:  # noqa: BLE001 -- one point's finalize failure shouldn't abort the whole run
                    logger.warning("finalize (slope stability) failed for %s", row["point_id"], exc_info=True)
                    stability_fs, stability_source = None, "missing_slope_or_depth"
        else:
            depth, source, insar_value = None, "tier2_not_built", None
            stability_fs, stability_source = None, "missing_slope_or_depth"

        patched["freeze_thaw_frequency"] = depth
        patched["insar_deformation"] = insar_value
        patched["slope_stability_factor"] = stability_fs
        patched["_thaw_depth_source"] = source
        patched["_slope_stability_source"] = stability_source

        async with checkpoint_lock:
            with checkpoint_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(patched) + "\n")
                f.flush()
        progress[0] += 1
        logger.info(
            "finalized %d/%d: %s (thaw_depth=%s insar=%s slope_stability_fs=%s)",
            progress[0], total, row["point_id"], depth, insar_value, stability_fs,
        )
        return patched


async def run_insar_extraction_for_corridor(sessionmaker, corridor_code: str, run_id: str, rows: list[dict]) -> None:
    """Runs `extract_point_metrics_for_job` once per already-`processed`
    InSARJob against every point's AOI from this run -- must happen before
    the finalize pass so `_historical_insar_deformation`'s DB lookup has
    something real to find."""
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == corridor_code))).scalar_one_or_none()
        if corridor is None:
            raise SystemExit(f"corridor '{corridor_code}' not found")
        jobs = (
            await db.execute(
                select(InSARJob).where(InSARJob.corridor_id == corridor.id, InSARJob.status == "processed")
            )
        ).scalars().all()
        logger.info("%d processed InSARJob(s) found for corridor '%s'", len(jobs), corridor_code)
        if not jobs:
            return

        settings = get_settings()

        aois = []
        for i, row in enumerate(rows):
            aoi = await create_training_aoi(db, run_id, row["label"], i, row["lat"], row["lon"])
            aois.append(aoi)

        total_written = 0
        for job in jobs:
            out_dir = Path(settings.data_dir) / "insar" / job.hyp3_job_id / "extracted"
            los_path = next(out_dir.rglob("*_los_disp.tif"), None) or next(out_dir.rglob("*_disp_los.tif"), None)
            vert_path = next(out_dir.rglob("*_vert_disp.tif"), None) or next(out_dir.rglob("*_disp_vert.tif"), None)
            corr_path = next(out_dir.rglob("*_corr.tif"), None)
            if los_path is None:
                logger.warning("job %s: no LOS product found under %s, skipping", job.hyp3_job_id, out_dir)
                continue
            written = await extract_point_metrics_for_job(db, job, los_path, vert_path, corr_path, aois)
            total_written += written
            logger.info("job %s: %d/%d points got a real InSARDeformationMetric row", job.hyp3_job_id, written, len(aois))
        logger.info("InSAR extraction complete: %d total real point-metric rows written across %d jobs", total_written, len(jobs))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corridor-code", default="thakot_dasu_kkh")
    p.add_argument("--source-rows-path", type=Path, default=DEFAULT_SOURCE_ROWS_PATH)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--run-id", default=None, help="reuse a specific run id to resume; omit for a fresh one")
    p.add_argument("--concurrency", type=int, default=5)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument(
        "--exclude-factors", default="", metavar="factor1,factor2",
        help="comma-separated factor names to exclude from fitting entirely (proposed weight forced to 0.0, "
             "current weight's budget redistributed across the rest) -- for a factor whose calibrated weight is "
             "judged unreliable (e.g. road_proximity_km, see DATASET_README.md's 'Reading the calibration "
             "results' section), not merely low-availability. Still runs the real InSAR/thaw-depth patch passes "
             "above; only affects the refit at the end.",
    )
    p.add_argument("--skip-insar-extraction", action="store_true", help="skip the point-based InSAR extraction step (e.g. no jobs processed yet)")
    return p.parse_args()


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    run_id = args.run_id or uuid.uuid4().hex[:12]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("patch run %s starting, source=%s", run_id, args.source_rows_path)

    rows = json.loads(args.source_rows_path.read_text(encoding="utf-8"))
    sessionmaker = get_sessionmaker()

    # --- Pass 1: gather ---
    gather_path = _checkpoint_path(args.output_dir, run_id, "gather")
    gathered = _load_checkpoint(gather_path)
    remaining_gather = [(i, r) for i, r in enumerate(rows) if r["point_id"] not in gathered]
    logger.info("pass 1 (gather): %d/%d already done, %d remaining", len(gathered), len(rows), len(remaining_gather))
    if remaining_gather:
        semaphore = asyncio.Semaphore(args.concurrency)
        lock = asyncio.Lock()
        progress = [0]
        await asyncio.gather(*(
            _gather_one_point(sessionmaker, semaphore, run_id, i, r, gather_path, lock, progress, len(remaining_gather))
            for i, r in remaining_gather
        ))
        gathered = _load_checkpoint(gather_path)

    # --- Anchor ---
    pairs = [
        (e["proxy_index"], e["real_soil_moisture"])
        for e in gathered.values()
        if e.get("proxy_index") is not None and e.get("real_soil_moisture") is not None
    ]
    logger.info("%d real (proxy_index, real_soil_moisture) pairs available for anchoring", len(pairs))
    try:
        proxy_scale = fit_proxy_to_smap(pairs)
        logger.info("fitted real anchored proxy scale: slope=%.4f intercept=%.4f", *proxy_scale)
    except ValueError as exc:
        proxy_scale = DEFAULT_PROXY_SCALE
        logger.warning("could not fit a real anchored scale (%s) -- using disclosed default %s", exc, DEFAULT_PROXY_SCALE)

    # --- InSAR extraction (before finalize, so the lookup has real data) ---
    if not args.skip_insar_extraction:
        await run_insar_extraction_for_corridor(sessionmaker, args.corridor_code, run_id, rows)
    else:
        logger.info("skipping InSAR extraction (--skip-insar-extraction)")

    # --- Pass 2: finalize ---
    rows_path = _checkpoint_path(args.output_dir, run_id, "rows")
    finalized = _load_checkpoint(rows_path)
    remaining_finalize = [(i, r) for i, r in enumerate(rows) if r["point_id"] not in finalized]
    logger.info("pass 2 (finalize): %d/%d already done, %d remaining", len(finalized), len(rows), len(remaining_finalize))
    if remaining_finalize:
        semaphore = asyncio.Semaphore(args.concurrency)
        lock = asyncio.Lock()
        progress = [0]
        await asyncio.gather(*(
            _finalize_one_point(sessionmaker, semaphore, run_id, i, r, proxy_scale, rows_path, lock, progress, len(remaining_finalize))
            for i, r in remaining_finalize
        ))
        finalized = _load_checkpoint(rows_path)

    patched_rows = list(finalized.values())
    if not patched_rows:
        raise SystemExit("no patched rows produced -- nothing to train on")

    final_json_path = args.output_dir / f"{run_id}_rows.json"
    final_json_path.write_text(json.dumps(patched_rows, indent=2), encoding="utf-8")
    logger.info("%d patched rows saved: %s", len(patched_rows), final_json_path)

    # --- Refit ---
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == args.corridor_code))).scalar_one_or_none()
        if corridor is None:
            raise SystemExit(f"corridor '{args.corridor_code}' not found")
        any_segment_aoi = (
            await db.execute(
                select(AOI).join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
                .where(CorridorSegment.corridor_id == corridor.id).limit(1)
            )
        ).scalar_one_or_none()
        if any_segment_aoi is None:
            raise SystemExit(f"no segment AOIs found for corridor '{args.corridor_code}'")
        thresholds = any_segment_aoi.config_snapshot["landslide_hazard_thresholds"]
        current_weights = any_segment_aoi.config_snapshot["landslide_hazard_weights"]

    exclude_factors = tuple(f.strip() for f in args.exclude_factors.split(",") if f.strip())
    logger.info(
        "fitting model on %d patched points%s...", len(patched_rows),
        f" (excluding {exclude_factors})" if exclude_factors else "",
    )
    result = run_training(patched_rows, thresholds, current_weights, cv_folds=args.cv_folds, exclude_factors=exclude_factors)

    metadata = {
        "corridor_code": args.corridor_code,
        "source_rows_path": str(args.source_rows_path),
        "proxy_scale": list(proxy_scale),
        "n_anchoring_pairs": len(pairs),
    }
    json_path, md_path = write_report(args.output_dir, run_id, result, metadata)
    logger.info("report written: %s / %s", json_path, md_path)


if __name__ == "__main__":
    asyncio.run(main())
