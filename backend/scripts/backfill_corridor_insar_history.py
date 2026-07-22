#!/usr/bin/env python
"""One-off: submit real historical HyP3 InSAR jobs for a corridor's own
COOLR historical events, so `backtest.py` can eventually resimulate
insar_deformation instead of leaving it Tier-2-deferred.

Deliberately scoped to just this corridor's bounded event list (not the
open-ended regional calibration set `train_landslide_weights.py` pulls) --
HyP3 is a free ASF DAAC service, so the real constraint is wall-clock time
(~20-30 min/job) and being a considerate user of a shared free resource, not
money, but that's still a reason to keep job submission targeted rather than
blanket (see `insar_hyp3.py`'s own "deliberate action, not a cron side
effect" precedent).

Submits only -- does not block on completion. The existing cron
`check_and_process_insar_jobs` (backend/app/ingestion/insar_hyp3.py) polls
real HyP3 status and extracts per-segment metrics once each job succeeds,
exactly as it already does for live jobs.

Usage:

    python backend/scripts/backfill_corridor_insar_history.py --corridor-code thakot_dasu_kkh
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from app.db.models.corridor import Corridor
from app.db.models.historical_events import HistoricalLandslideEvent
from app.db.models.insar import InSARJob
from app.db.session import get_sessionmaker
from app.ingestion.insar_hyp3 import SENTINEL1_LAUNCH_DATE, submit_insar_job_for_corridor_at_date

logger = logging.getLogger("backfill_corridor_insar_history")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corridor-code", default="thakot_dasu_kkh")
    p.add_argument("--dry-run", action="store_true", help="list what would be submitted without submitting real jobs")
    return p.parse_args()


def _already_covered(event_date, existing_jobs: list[InSARJob]) -> bool:
    """A job already brackets this event's date if its reference/secondary
    acquisition window spans it -- same bracketing condition
    `_historical_insar_deformation` (backtest.py) will later query with,
    checked here up front so a second run of this script doesn't resubmit
    real jobs for events already covered."""
    return any(job.reference_acquired_at <= event_date <= job.secondary_acquired_at for job in existing_jobs)


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()

    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == args.corridor_code))).scalar_one_or_none()
        if corridor is None:
            raise SystemExit(f"corridor '{args.corridor_code}' not found -- run POST /admin/corridors/reload first")

        events = (
            await db.execute(
                select(HistoricalLandslideEvent).where(HistoricalLandslideEvent.corridor_id == corridor.id)
            )
        ).scalars().all()
        existing_jobs = (
            await db.execute(select(InSARJob).where(InSARJob.corridor_id == corridor.id))
        ).scalars().all()

        submitted, skipped = [], []
        for event in events:
            if event.event_date is None:
                skipped.append((event.title, "no event_date"))
                continue
            if event.event_date < SENTINEL1_LAUNCH_DATE:
                skipped.append((event.title, f"predates Sentinel-1 launch ({SENTINEL1_LAUNCH_DATE.date()})"))
                continue
            if _already_covered(event.event_date, existing_jobs):
                skipped.append((event.title, "already covered by an existing InSARJob"))
                continue

            if args.dry_run:
                submitted.append((event.title, event.event_date.date(), "DRY-RUN, not submitted"))
                continue

            try:
                job = await submit_insar_job_for_corridor_at_date(db, corridor, event.event_date)
                submitted.append((event.title, event.event_date.date(), job.hyp3_job_id))
                existing_jobs.append(job)  # so a later event on the same pair-window isn't double-submitted this run
            except Exception as exc:  # noqa: BLE001 -- one event's transient network/API failure (real, observed live against hyp3-api.asf.alaska.edu) shouldn't abort the whole backfill
                skipped.append((event.title, f"{type(exc).__name__}: {exc}"))

        logger.info("submitted %d real HyP3 jobs, skipped %d events", len(submitted), len(skipped))
        for title, date, ref in submitted:
            logger.info("  SUBMITTED: %s (%s) -> %s", title, date, ref)
        for title, reason in skipped:
            logger.info("  skipped: %s -- %s", title, reason)


if __name__ == "__main__":
    asyncio.run(main())
