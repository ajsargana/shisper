#!/usr/bin/env python
"""Resumable wrapper around `backtest_all_events` for slow/flaky-network
environments: `GET /corridors/{code}/hazard/backtest` resimulates every real
historical event in one all-or-nothing pass -- each event can need dozens of
individual real ERA5/CDS/SMAP/Sentinel-2 calls, so on a genuinely slow or
intermittently-down network a single run may never complete, and killing it
(client or process) loses everything computed so far.

This script instead resimulates one event at a time and writes a checkpoint
file to disk after each one, so re-running it later resumes from wherever it
left off -- already-resimulated events are never redone. Uses the exact same
`resimulate_event`/`summarize_backtest_results` functions as the live
endpoint, just called incrementally; output shape matches
`GET .../hazard/backtest` exactly (plus a `pending_events` count).

Usage:

    python backend/scripts/run_backtest_checkpointed.py --corridor-code thakot_dasu_kkh
    python backend/scripts/run_backtest_checkpointed.py --corridor-code thakot_dasu_kkh --report-only
"""

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from app.config import get_settings
from app.db.models.corridor import Corridor
from app.db.models.historical_events import HistoricalLandslideEvent
from app.db.session import get_sessionmaker
from app.plugins.landslide_hazard_engine.backtest import resimulate_event, summarize_backtest_results

logger = logging.getLogger("run_backtest_checkpointed")


def _checkpoint_path(corridor_code: str) -> Path:
    settings = get_settings()
    return Path(settings.data_dir) / "backtest_checkpoints" / f"{corridor_code}.json"


def _load_checkpoint(path: Path) -> dict:
    if not path.exists():
        return {"results": {}}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_checkpoint(path: Path, checkpoint: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint["updated_at"] = datetime.now(timezone.utc).isoformat()
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f, indent=2, default=str)
    tmp_path.replace(path)  # atomic on POSIX -- a kill mid-write can't corrupt the real checkpoint file


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corridor-code", default="thakot_dasu_kkh")
    p.add_argument("--report-only", action="store_true", help="print current checkpoint progress without doing any new work")
    return p.parse_args()


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    checkpoint_path = _checkpoint_path(args.corridor_code)
    checkpoint = _load_checkpoint(checkpoint_path)

    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == args.corridor_code))).scalar_one_or_none()
        if corridor is None:
            raise SystemExit(f"corridor '{args.corridor_code}' not found -- run POST /admin/corridors/reload first")

        events = (
            await db.execute(select(HistoricalLandslideEvent).where(HistoricalLandslideEvent.corridor_id == corridor.id))
        ).scalars().all()

        if not args.report_only:
            pending = [e for e in events if str(e.id) not in checkpoint["results"]]
            logger.info(
                "%d/%d events already checkpointed, resimulating %d pending...",
                len(events) - len(pending), len(events), len(pending),
            )
            for i, event in enumerate(pending):
                logger.info("resimulating %d/%d: %s (%s)", i + 1, len(pending), event.title, event.event_date)
                try:
                    result = await resimulate_event(db, event)
                except Exception as exc:  # noqa: BLE001 -- a transient failure (network flakiness) leaves this event
                    # unresolved for the NEXT run to retry, rather than permanently recording a false "skip".
                    logger.warning("transient failure on %s, will retry next run: %s: %s", event.title, type(exc).__name__, exc)
                    continue
                checkpoint["results"][str(event.id)] = result
                _save_checkpoint(checkpoint_path, checkpoint)
                logger.info(
                    "checkpointed %s -> %s",
                    event.title, "skipped" if result["skipped"] else result["resimulated_risk_level"],
                )

    results = list(checkpoint["results"].values())
    summary = summarize_backtest_results(results, total_events=len(events))
    summary["pending_events"] = len(events) - len(results)

    print(json.dumps(summary, indent=2, default=str))
    logger.info(
        "%d/%d events resimulated (%d still pending) -- recall_elevated_or_above=%s",
        len(results), len(events), summary["pending_events"], summary["recall_elevated_or_above"],
    )


if __name__ == "__main__":
    asyncio.run(main())
