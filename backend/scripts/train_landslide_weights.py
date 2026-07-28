#!/usr/bin/env python
"""CLI entrypoint for offline regional landslide-hazard weight calibration.

Not a live plugin -- run manually, e.g.:

    python backend/scripts/train_landslide_weights.py \\
        --corridor-code thakot_dasu_kkh --buffer-km 75 --cleanup

Or a fast, cheap, still-hits-real-APIs smoke test before a full run:

    python backend/scripts/train_landslide_weights.py --dry-run --cleanup

Requires the real corridor already loaded in the DB (via
POST /admin/corridors/reload) -- this script reads that corridor's own
bbox (to derive the widened regional training bbox) and its
landslide_hazard_thresholds/landslide_hazard_weights (to normalize factors
and to know the "current" weights the proposed ones are compared against).
See backend/scripts/landslide_training/__init__.py's module docstring and
docs/research/landslide_hazard_factors_literature_review.md's "Additional
Research" section for the full methodology."""

import argparse
import asyncio
import json
import logging
import random
import sys
import uuid
from pathlib import Path

# Runnable directly as `python backend/scripts/train_landslide_weights.py`
# from anywhere -- Python only auto-adds this script's own directory
# (backend/scripts/) to sys.path, not `backend/` itself, so `app.*`/
# `scripts.*` imports below would otherwise fail regardless of CWD. Must
# run before those imports.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.session import get_sessionmaker
from app.ingestion.gem_faults import fetch_faults_for_corridor
from app.ingestion.osm_rivers import _corridor_bbox, fetch_rivers_for_corridor
from app.ingestion.osm_roads import fetch_roads_for_corridor
from scripts.landslide_training.aoi_provisioning import create_training_aoi, ensure_pseudo_corridor
from scripts.landslide_training.cleanup import purge_training_run
from scripts.landslide_training.feature_extraction import _faults_roads_and_rivers_in_bbox, extract_features_for_point
from scripts.landslide_training.fit_model import run_training
from scripts.landslide_training.report import write_report
from scripts.landslide_training.sampling import (
    expand_bbox_km,
    fetch_positive_samples,
    fetch_positive_samples_from_db,
    generate_negative_samples,
    generate_negative_samples_road_matched,
)

logger = logging.getLogger("train_landslide_weights")

DEFAULT_OUTPUT_DIR = Path(__file__).parent / "landslide_training" / "output"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corridor-code", default="thakot_dasu_kkh")
    p.add_argument("--buffer-km", type=float, default=75.0, help="widens the corridor's own bbox by this much for the regional training pull")
    p.add_argument("--exclusion-km", type=float, default=1.0, help="negatives must be at least this far from any known positive")
    p.add_argument("--negative-ratio", type=float, default=1.0, help="negatives generated per positive")
    p.add_argument(
        "--negative-sampling", choices=("road_matched", "uniform"), default="road_matched",
        help="'road_matched' (default) stratifies generated negatives to match the real positives' own "
             "road_proximity_km distribution -- see sampling.py's generate_negative_samples_road_matched "
             "docstring for why (plain uniform negatives turned out to have an almost non-overlapping "
             "road-distance distribution from real COOLR positives, confounding that factor's calibrated "
             "weight with how the two classes were sampled rather than real hazard). 'uniform' is the "
             "original random-anywhere-in-bbox strategy, kept for comparison.",
    )
    p.add_argument("--n-positives", type=int, default=None, help="cap the number of positives used (after fetching); omit for no cap")
    p.add_argument("--n-negatives", type=int, default=None, help="cap the number of negatives generated; overrides --negative-ratio if set")
    p.add_argument(
        "--positives-source", choices=("live", "db"), default="live",
        help="'live' fetches a fresh regional COOLR pull (real, but that service can be slow/degraded); "
             "'db' reuses this corridor's already-ingested historical_landslide_events rows instead -- "
             "same real COOLR data, just a smaller corridor-bounded sample and zero live COOLR queries",
    )
    p.add_argument(
        "--concurrency", type=int, default=5,
        help="max training points processed concurrently during feature extraction. Each worker "
             "opens its own DB session (AsyncSession isn't safe to share across concurrent "
             "coroutines) -- kept moderate by default to avoid hammering rate-limited free APIs "
             "(CDS/ERA5 especially -- see backtest.py's module docstring on how slow/flaky it "
             "already is serially) and over-spawning the hard-timeout subprocess workers used for "
             "SMAP/Sentinel-2 fetches",
    )
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--cleanup", action="store_true", help="purge all ephemeral training rows for this run after writing the report")
    p.add_argument("--dry-run", action="store_true", help="small real end-to-end smoke test -- defaults --n-positives/--n-negatives to 2 if not explicitly set")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--seed", type=int, default=None, help="random seed for negative-sample generation, for reproducibility")
    p.add_argument(
        "--dem-source", choices=("glo30", "hma_8m"), default="glo30",
        help="terrain DEM for feature extraction. 'hma_8m' uses the real NASA HMA 8m DEM "
             "(nodata-safe) wherever it covers a training point, with GLO-30 fallback off-coverage; "
             "'glo30' (default) uses Copernicus GLO-30 30m for every point, as originally calibrated.",
    )
    p.add_argument(
        "--run-id", default=None,
        help="reuse a specific run id to resume a previous run after an interruption (network outage, "
             "killed process, etc.) -- each point is checkpointed to {run_id}_rows.jsonl as soon as it "
             "finishes, so a resume skips already-completed points instead of redoing them. Omit for a "
             "fresh run id (no resume).",
    )
    return p.parse_args()


async def _process_point(
    sessionmaker, semaphore: asyncio.Semaphore, run_id: str, index: int, total: int, point,
    density_inventory: list, fault_geoms: list, road_geoms: list, river_geoms: list, crs_projected: str,
    progress: list[int], checkpoint_path: Path, checkpoint_lock: asyncio.Lock, dem_source: str = "glo30",
) -> dict | None:
    """One training point's full pipeline (AOI provisioning + extraction),
    bounded by `semaphore` and using its own DB session -- safe to run
    concurrently with other points since nothing here touches shared
    mutable DB state (each point's AOI/DEM/terrain/hydrology rows are keyed
    by its own unique aoi_id; `density_inventory`/`fault_geoms`/`road_geoms`
    are read-only Python lists shared by reference, never DB sessions).

    A successful row is appended to `checkpoint_path` (JSONL, one point per
    line) immediately, not just returned -- extraction hits real, sometimes
    flaky external APIs over a run that can take hours, and losing an
    already-completed point's real fetches to a later interruption (network
    outage, restarted container) is exactly the failure this guards against.
    Only successes are checkpointed: a failed point is left out on purpose so
    a resume retries it, since most failures here are transient (network),
    not permanent."""
    async with semaphore:
        logger.info("extracting features %d/%d: %s (label=%d)", index + 1, total, point.point_id, point.label)
        row: dict | None = None
        async with sessionmaker() as db:
            try:
                aoi = await create_training_aoi(db, run_id, point.label, index, point.lat, point.lon, crs_projected)
                row = await extract_features_for_point(db, aoi, point, density_inventory, fault_geoms, road_geoms, river_geoms, dem_source=dem_source)
            except Exception:  # noqa: BLE001 -- one point's total extraction failure shouldn't abort the whole run
                logger.exception("feature extraction failed for %s -- skipping", point.point_id)
        if row is not None:
            async with checkpoint_lock:
                with checkpoint_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                    f.flush()
        progress[0] += 1
        logger.info("finished %d/%d: %s (%s)", progress[0], total, point.point_id, "ok" if row is not None else "failed")
        return row


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()

    if args.dry_run:
        if args.n_positives is None:
            args.n_positives = 2
        if args.n_negatives is None:
            args.n_negatives = 2
        logger.warning("--dry-run: capping to %d positives / %d negatives -- still hits real external APIs", args.n_positives, args.n_negatives)

    run_id = args.run_id or uuid.uuid4().hex[:12]
    logger.info("training run %s starting for corridor '%s'", run_id, args.corridor_code)

    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == args.corridor_code))).scalar_one_or_none()
        if corridor is None:
            raise SystemExit(f"corridor '{args.corridor_code}' not found -- run POST /admin/corridors/reload first")

        any_segment_aoi = (
            await db.execute(
                select(AOI)
                .join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
                .where(CorridorSegment.corridor_id == corridor.id)
                .limit(1)
            )
        ).scalar_one_or_none()
        if any_segment_aoi is None:
            raise SystemExit(f"no segment AOIs found for corridor '{args.corridor_code}' -- run POST /admin/corridors/reload first")
        thresholds = any_segment_aoi.config_snapshot["landslide_hazard_thresholds"]
        current_weights = any_segment_aoi.config_snapshot["landslide_hazard_weights"]
        crs_projected = any_segment_aoi.config_snapshot["crs_projected"]

        corridor_bbox = await _corridor_bbox(db, corridor)
        training_bbox = expand_bbox_km(corridor_bbox, args.buffer_km)
        logger.info("training bbox (corridor + %.0fkm buffer): %s", args.buffer_km, training_bbox)

        if args.positives_source == "db":
            logger.info("reusing already-ingested COOLR events for this corridor (no live COOLR query)...")
            positives = await fetch_positive_samples_from_db(db, corridor)
        else:
            logger.info("fetching real regional COOLR positives...")
            positives = await fetch_positive_samples(training_bbox)

        # Full, uncapped real COOLR catalog for the region -- the independent
        # inventory the historical_landslide_density factor is measured
        # against (point-in-time, strict temporal cutoff, see
        # feature_extraction._count_prior_inventory_events). Captured BEFORE
        # the --n-positives cap so a smaller sampled training set still sees
        # the complete real prior-event inventory, and kept independent of the
        # +/- eval labels to avoid the density-feature leakage that inflated
        # the earlier n=22 run's 0.300 weight / 0.900 AUC.
        density_inventory = list(positives)

        if args.n_positives is not None:
            positives = positives[: args.n_positives]
        if not positives:
            raise SystemExit("no real COOLR positives with a usable event_date found -- cannot proceed")
        logger.info("%d real positives (source=%s)", len(positives), args.positives_source)

        # Roads (and faults/rivers) must be fetched *before* negative
        # generation when --negative-sampling=road_matched, since that
        # strategy needs real road geometries to stratify against -- moved
        # ahead of the old post-negative-generation fetch below (the plain
        # `uniform` strategy doesn't need them yet, but fetching once up
        # front is simpler than threading a conditional fetch order through
        # both branches).
        pseudo_corridor = await ensure_pseudo_corridor(db, training_bbox)
        logger.info("fetching real faults/roads/rivers for the training region (scaffold corridor '%s')...", pseudo_corridor.code)
        await fetch_faults_for_corridor(db, pseudo_corridor)
        await fetch_roads_for_corridor(db, pseudo_corridor)
        await fetch_rivers_for_corridor(db, pseudo_corridor)
        fault_geoms, road_geoms, river_geoms = await _faults_roads_and_rivers_in_bbox(db, training_bbox)
        logger.info(
            "%d fault traces / %d road ways / %d river features in training bbox",
            len(fault_geoms), len(road_geoms), len(river_geoms),
        )

        negative_count = args.n_negatives if args.n_negatives is not None else round(len(positives) * args.negative_ratio)
        rng = random.Random(args.seed)
        if args.negative_sampling == "road_matched":
            logger.info("generating %d road-distance-matched negatives...", negative_count)
            negatives = generate_negative_samples_road_matched(
                positives, training_bbox, negative_count, road_geoms, crs_projected, args.exclusion_km, rng=rng,
            )
        else:
            negatives = generate_negative_samples(positives, training_bbox, negative_count, args.exclusion_km, rng)
        logger.info("%d generated negatives (sampling=%s)", len(negatives), args.negative_sampling)

        all_points = positives + negatives

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / f"{run_id}_rows.jsonl"
    completed_rows: dict[str, dict] = {}
    if checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            completed_rows[row["point_id"]] = row
        logger.info(
            "resuming run %s: %d point(s) already checkpointed in %s",
            run_id, len(completed_rows), checkpoint_path,
        )

    remaining = [(i, point) for i, point in enumerate(all_points) if point.point_id not in completed_rows]
    logger.info(
        "extracting features for %d/%d remaining points (%d already done) -- "
        "%d concurrent workers, each with its own DB session...",
        len(remaining), len(all_points), len(completed_rows), args.concurrency,
    )

    semaphore = asyncio.Semaphore(args.concurrency)
    checkpoint_lock = asyncio.Lock()
    progress = [0]
    results = await asyncio.gather(*(
        _process_point(
            sessionmaker, semaphore, run_id, i, len(all_points), point,
            density_inventory, fault_geoms, road_geoms, river_geoms, crs_projected, progress,
            checkpoint_path, checkpoint_lock, args.dem_source,
        )
        for i, point in remaining
    ))
    rows = list(completed_rows.values()) + [row for row in results if row is not None]

    if not rows:
        raise SystemExit("no points survived feature extraction -- nothing to train on")

    rows_json_path = args.output_dir / f"{run_id}_rows.json"
    rows_json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    logger.info(
        "%d raw per-point rows saved: %s (incremental checkpoint: %s) -- extraction is the "
        "expensive part of this script (DEM/hydrology/rainfall/freeze-thaw/etc. per point), so "
        "any future re-fit (different CV strategy, weight recipe, or factor) can load this file "
        "directly instead of re-running extraction",
        len(rows), rows_json_path, checkpoint_path,
    )

    logger.info("fitting model on %d extracted points...", len(rows))
    result = run_training(rows, thresholds, current_weights, cv_folds=args.cv_folds)

    metadata = {
        "corridor_code": args.corridor_code,
        "buffer_km": args.buffer_km,
        "exclusion_km": args.exclusion_km,
        "training_bbox": list(training_bbox),
        "seed": args.seed,
        "positives_source": args.positives_source,
    }
    json_path, md_path = write_report(args.output_dir, run_id, result, metadata)
    logger.info("report written: %s / %s", json_path, md_path)

    if args.cleanup:
        async with sessionmaker() as db:
            summary = await purge_training_run(db, run_id)
        logger.info("cleanup: %s", summary)
    else:
        logger.info("training AOIs left in place (active=False) -- rerun with --cleanup to purge them")


if __name__ == "__main__":
    asyncio.run(main())
