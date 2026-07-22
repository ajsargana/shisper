#!/usr/bin/env python
"""Real InSAR backfill for the regional calibration set (Part 2 of the
thaw-depth/InSAR plan) -- unlike `backfill_corridor_insar_history.py`
(bounded to the 14-event corridor backtest), this targets the wider
`kkh172v1_rows.json` training set: 64/157 points have a
`reference_date >= SENTINEL1_LAUNCH_DATE`, needing a minimal set of
~24-day HyP3 windows to cover them, computed here rather than one job per
point (jobs are submitted per corridor+date, not per point -- see
insar_hyp3.py's module docstring).

Three real, separately-runnable steps, deliberately not chained
automatically -- each one should be reviewed before the next spends real
cost:

    --check-coverage   Free asf_search metadata query only, zero HyP3 cost.
                        Confirms whether real Sentinel-1 frames actually
                        contain the WIDER 75km-buffered training bbox (not
                        just the corridor's own small bbox, which
                        find_coherent_pair/_for_window already assume by
                        default) for a sample of the computed windows.
    --submit-one        Submits exactly one real HyP3 job (the first
                        computed window) and stops -- for validating the new
                        point-based extraction logic end-to-end before
                        committing to the full batch.
    --submit-remaining  Submits every computed window except ones that
                        already have a processed (or in-flight) InSARJob
                        covering it -- safe to re-run/resume.

Run via `docker compose exec -T backend python scripts/insar_training_backfill.py ...`
-- needs the same real Earthdata/HyP3 credentials as every other InSAR
script in this codebase."""

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from app.config import get_settings
from app.db.models.corridor import Corridor
from app.db.models.insar import InSARJob
from app.db.session import get_sessionmaker
from app.ingestion.insar_hyp3 import (
    MAX_TEMPORAL_BASELINE_DAYS,
    SENTINEL1_LAUNCH_DATE,
    extract_point_metrics_for_job,
    find_coherent_pair_for_window,
    submit_insar_job_for_corridor_at_date,
)
from app.ingestion.osm_rivers import _corridor_bbox
from scripts.landslide_training.aoi_provisioning import create_training_aoi
from scripts.landslide_training.sampling import expand_bbox_km, haversine_km

logger = logging.getLogger("insar_training_backfill")

DEFAULT_ROWS_PATH = Path(__file__).parent / "landslide_training" / "output" / "kkh172v1_rows.json"
DEFAULT_TRAINING_BUFFER_KM = 75.0  # matches train_landslide_weights.py's own --buffer-km default


def compute_coverage_windows(dates: list[datetime], window_days: int = MAX_TEMPORAL_BASELINE_DAYS) -> list[datetime]:
    """Greedy clustering: sorted real dates are grouped so consecutive dates
    within `window_days` of the cluster's start share one representative
    target date (returned as each cluster's own midpoint, not its start --
    a job's coherent pair is chosen by proximity to `target_date`, so
    centering it improves the odds the resulting ~24-day baseline actually
    brackets every point in the cluster, not just the earliest one)."""
    if not dates:
        return []
    sorted_dates = sorted(dates)
    clusters: list[list[datetime]] = []
    for d in sorted_dates:
        if not clusters or (d - clusters[-1][0]).days > window_days:
            clusters.append([d])
        else:
            clusters[-1].append(d)

    targets = []
    for cluster in clusters:
        epoch_seconds = [d.timestamp() for d in cluster]
        midpoint = datetime.fromtimestamp(sum(epoch_seconds) / len(epoch_seconds), tz=timezone.utc)
        targets.append(midpoint)
    return targets


def _load_post_s1_dates(rows_path: Path) -> list[datetime]:
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    dates = []
    for row in rows:
        ref = row.get("reference_date")
        if ref is None:
            continue
        dt = datetime.fromisoformat(ref)
        if dt >= SENTINEL1_LAUNCH_DATE:
            dates.append(dt)
    return dates


async def check_coverage(corridor_code: str, rows_path: Path, sample_size: int) -> None:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == corridor_code))).scalar_one_or_none()
        if corridor is None:
            raise SystemExit(f"corridor '{corridor_code}' not found")
        corridor_bbox = await _corridor_bbox(db, corridor)
    training_bbox = expand_bbox_km(corridor_bbox, DEFAULT_TRAINING_BUFFER_KM)

    dates = _load_post_s1_dates(rows_path)
    windows = compute_coverage_windows(dates)
    logger.info("%d post-Sentinel-1 dated points -> %d candidate windows", len(dates), len(windows))
    sample = windows[:sample_size]

    logger.info("corridor_bbox=%s", corridor_bbox)
    logger.info("training_bbox (+%.0fkm)=%s", DEFAULT_TRAINING_BUFFER_KM, training_bbox)

    corridor_hits, training_hits = 0, 0
    for target_date in sample:
        corridor_pair = find_coherent_pair_for_window(corridor_bbox, target_date)
        training_pair = find_coherent_pair_for_window(training_bbox, target_date)
        corridor_hits += corridor_pair is not None
        training_hits += training_pair is not None
        logger.info(
            "target=%s: corridor_bbox_pair=%s training_bbox_pair=%s",
            target_date.date(),
            "FOUND" if corridor_pair else "none",
            "FOUND" if training_pair else "none",
        )

    logger.info(
        "coverage check complete: %d/%d windows have a real pair against corridor_bbox, "
        "%d/%d against the wider training_bbox",
        corridor_hits, len(sample), training_hits, len(sample),
    )


async def submit_one(corridor_code: str, rows_path: Path) -> None:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == corridor_code))).scalar_one_or_none()
        if corridor is None:
            raise SystemExit(f"corridor '{corridor_code}' not found")

        dates = _load_post_s1_dates(rows_path)
        windows = compute_coverage_windows(dates)
        if not windows:
            raise SystemExit("no post-Sentinel-1 dated points found -- nothing to submit")

        target_date = windows[0]
        logger.info("submitting exactly 1 real HyP3 job for target_date=%s", target_date.date())
        job = await submit_insar_job_for_corridor_at_date(db, corridor, target_date)
        logger.info(
            "submitted: hyp3_job_id=%s reference=%s secondary=%s baseline_days=%d status=%s",
            job.hyp3_job_id, job.reference_scene, job.secondary_scene, job.temporal_baseline_days, job.status,
        )


# Real HyP3 status codes are uppercase ("PENDING", "RUNNING", "SUCCEEDED",
# "FAILED"); only this codebase's own post-extraction marker ("processed")
# is lowercase (see insar_hyp3.py's check_and_process_insar_jobs). A window
# is "covered" by any job that's submitted and not yet known-failed --
# comparing case-sensitively against only the lowercase/subset forms would
# miss real in-flight jobs and risk a duplicate submission on resume.
_NOT_YET_FAILED_STATUSES = {"processed", "PENDING", "RUNNING", "SUCCEEDED"}


def _submission_checkpoint_path(corridor_code: str) -> Path:
    return DEFAULT_ROWS_PATH.parent / f"{corridor_code}_insar_submissions.jsonl"


def _load_submission_checkpoint(checkpoint_path: Path) -> list[dict]:
    if not checkpoint_path.exists():
        return []
    return [json.loads(line) for line in checkpoint_path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def submit_remaining(corridor_code: str, rows_path: Path) -> None:
    """Submits every computed window not already covered, checkpointing each
    real submission to a JSONL file immediately (append + flush) as it
    happens -- independent of the DB write `submit_insar_job_for_corridor_at_date`
    already does, so a mid-run interruption (this session has hit several:
    network outages, killed processes, restarted containers) leaves a fast,
    human-readable, resumable record on disk, not just DB state that needs a
    query to inspect. Re-running this function skips any window already
    checkpointed OR already covered by an existing DB job -- safe to resume."""
    checkpoint_path = _submission_checkpoint_path(corridor_code)
    already_submitted_dates = {
        datetime.fromisoformat(entry["target_date"]) for entry in _load_submission_checkpoint(checkpoint_path)
    }
    if already_submitted_dates:
        logger.info(
            "resuming: %d target date(s) already checkpointed in %s", len(already_submitted_dates), checkpoint_path,
        )

    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == corridor_code))).scalar_one_or_none()
        if corridor is None:
            raise SystemExit(f"corridor '{corridor_code}' not found")

        existing_jobs = (
            await db.execute(select(InSARJob).where(InSARJob.corridor_id == corridor.id))
        ).scalars().all()

        def _already_covered(target_date: datetime) -> bool:
            if target_date in already_submitted_dates:
                return True
            return any(
                job.reference_acquired_at <= target_date <= job.secondary_acquired_at
                for job in existing_jobs
                if job.status in _NOT_YET_FAILED_STATUSES
            )

        dates = _load_post_s1_dates(rows_path)
        windows = compute_coverage_windows(dates)
        remaining = [w for w in windows if not _already_covered(w)]
        logger.info(
            "%d total windows, %d already covered, %d remaining to submit",
            len(windows), len(windows) - len(remaining), len(remaining),
        )

        for i, target_date in enumerate(remaining):
            logger.info("submitting %d/%d: target_date=%s", i + 1, len(remaining), target_date.date())
            try:
                job = await submit_insar_job_for_corridor_at_date(db, corridor, target_date)
                logger.info("  submitted: hyp3_job_id=%s status=%s", job.hyp3_job_id, job.status)
                with checkpoint_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "target_date": target_date.isoformat(),
                        "hyp3_job_id": job.hyp3_job_id,
                        "status": job.status,
                        "reference_scene": job.reference_scene,
                        "secondary_scene": job.secondary_scene,
                        "temporal_baseline_days": job.temporal_baseline_days,
                    }) + "\n")
                    f.flush()
            except ValueError as exc:
                # Not checkpointed as submitted -- a real failure to find a
                # coherent pair for this window, left out on purpose so a
                # resume retries it (same "only checkpoint successes"
                # philosophy as train_landslide_weights.py's row checkpoint).
                logger.warning("  skipped %s: %s", target_date.date(), exc)


async def validate_test_job(corridor_code: str, rows_path: Path, sample_size: int) -> None:
    """Validates the new point-based extraction (`extract_point_metrics_for_job`)
    end-to-end against a real, already-`processed` job, and empirically
    answers how far that job's real product extent reaches beyond the
    corridor -- the question `--check-coverage` couldn't answer from search
    metadata alone. Creates fresh ephemeral training AOIs (idempotent by
    code, per this session's earlier fix) for the `sample_size` points
    geographically closest to the corridor, since those are the ones most
    likely to actually fall inside a corridor-anchored product's real extent."""
    settings = get_settings()
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == corridor_code))).scalar_one_or_none()
        if corridor is None:
            raise SystemExit(f"corridor '{corridor_code}' not found")
        job = (
            await db.execute(
                select(InSARJob)
                .where(InSARJob.corridor_id == corridor.id, InSARJob.status == "processed")
                .order_by(InSARJob.submitted_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if job is None:
            raise SystemExit(
                "no 'processed' InSARJob found yet for this corridor -- run "
                "POST /admin/ingest/insar-hyp3/run-now until the submitted test job finishes"
            )
        logger.info("validating against job %s (hyp3_job_id=%s)", job.id, job.hyp3_job_id)

        out_dir = Path(settings.data_dir) / "insar" / job.hyp3_job_id / "extracted"
        los_path = next(out_dir.rglob("*_los_disp.tif"), None) or next(out_dir.rglob("*_disp_los.tif"), None)
        vert_path = next(out_dir.rglob("*_vert_disp.tif"), None) or next(out_dir.rglob("*_disp_vert.tif"), None)
        corr_path = next(out_dir.rglob("*_corr.tif"), None)
        if los_path is None:
            raise SystemExit(f"no LOS displacement GeoTIFF found under {out_dir} -- was this job actually processed?")
        logger.info("los_path=%s vert_path=%s corr_path=%s", los_path, vert_path, corr_path)

        rows = json.loads(rows_path.read_text(encoding="utf-8"))
        corridor_bbox = await _corridor_bbox(db, corridor)
        center_lat = (corridor_bbox[1] + corridor_bbox[3]) / 2
        center_lon = (corridor_bbox[0] + corridor_bbox[2]) / 2
        rows_with_dist = sorted(rows, key=lambda r: haversine_km(center_lat, center_lon, r["lat"], r["lon"]))
        sample = rows_with_dist[:sample_size]

        aois = []
        for i, row in enumerate(sample):
            aoi = await create_training_aoi(db, "insarval", label=1, index=i, lat=row["lat"], lon=row["lon"])
            aois.append(aoi)
            dist_km = haversine_km(center_lat, center_lon, row["lat"], row["lon"])
            logger.info("  sample point %d: %s at %.1fkm from corridor center", i, row["point_id"], dist_km)

        written = await extract_point_metrics_for_job(db, job, los_path, vert_path, corr_path, aois)
        logger.info("extraction complete: %d/%d sample points got a real InSARDeformationMetric row", written, len(aois))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corridor-code", default="thakot_dasu_kkh")
    p.add_argument("--rows-path", type=Path, default=DEFAULT_ROWS_PATH)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-coverage", action="store_true")
    group.add_argument("--submit-one", action="store_true")
    group.add_argument("--submit-remaining", action="store_true")
    group.add_argument("--validate-test-job", action="store_true")
    p.add_argument("--sample-size", type=int, default=8, help="how many windows/points to sample for --check-coverage/--validate-test-job")
    return p.parse_args()


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    if args.check_coverage:
        await check_coverage(args.corridor_code, args.rows_path, args.sample_size)
    elif args.submit_one:
        await submit_one(args.corridor_code, args.rows_path)
    elif args.submit_remaining:
        await submit_remaining(args.corridor_code, args.rows_path)
    elif args.validate_test_job:
        await validate_test_job(args.corridor_code, args.rows_path, args.sample_size)


if __name__ == "__main__":
    asyncio.run(main())
