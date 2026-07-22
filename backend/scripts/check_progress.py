#!/usr/bin/env python
"""Read-only status check for the three long-running jobs from the
thaw-depth/InSAR re-calibration effort: the 14-event backtest re-run, the
157-point patch-and-refit gather/finalize passes, and the corridor's real
HyP3 InSAR jobs. Does not start, stop, or modify anything -- safe to run
anytime, as often as you like.

Usage (from the host):

    docker compose exec backend python scripts/check_progress.py

Or with a live-updating view (re-runs every 30s until Ctrl+C):

    docker compose exec backend python scripts/check_progress.py --watch
"""

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import func, select

from app.config import get_settings
from app.db.models.insar import InSARJob
from app.db.session import get_sessionmaker

PATCH_RUN_ID = "kkh172patch1"
PATCH_OUTPUT_DIR = Path(__file__).parent / "landslide_training" / "output"
BACKTEST_CORRIDOR_CODE = "thakot_dasu_kkh"
TOTAL_BACKTEST_EVENTS = 14
TOTAL_PATCH_POINTS = 157


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _print_backtest_status() -> None:
    settings = get_settings()
    path = Path(settings.data_dir) / "backtest_checkpoints" / f"{BACKTEST_CORRIDOR_CODE}.json"
    if not path.exists():
        print(f"[backtest] no checkpoint file yet at {path}")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    n = len(data.get("results", {}))
    print(f"[backtest] {n}/{TOTAL_BACKTEST_EVENTS} events resimulated, last update: {data.get('updated_at')}")


def _print_patch_status() -> None:
    gather_path = PATCH_OUTPUT_DIR / f"{PATCH_RUN_ID}_gather.jsonl"
    rows_path = PATCH_OUTPUT_DIR / f"{PATCH_RUN_ID}_rows.jsonl"
    n_gather = _count_jsonl(gather_path)
    n_rows = _count_jsonl(rows_path)
    print(f"[patch]    pass 1 (gather):   {n_gather}/{TOTAL_PATCH_POINTS} points")
    print(f"[patch]    pass 2 (finalize): {n_rows}/{TOTAL_PATCH_POINTS} points")
    final_path = PATCH_OUTPUT_DIR / f"{PATCH_RUN_ID}_rows.json"
    if final_path.exists():
        print(f"[patch]    DONE -- final output written to {final_path}")


async def _print_insar_status() -> None:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        result = await db.execute(select(InSARJob.status, func.count()).group_by(InSARJob.status))
        counts = dict(result.all())
    total = sum(counts.values())
    parts = ", ".join(f"{status}={count}" for status, count in sorted(counts.items()))
    print(f"[insar]    {total} jobs total -- {parts}")


async def _run_once() -> None:
    print(f"=== progress check @ {datetime.now(timezone.utc).isoformat()} ===")
    _print_backtest_status()
    _print_patch_status()
    await _print_insar_status()
    print()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--watch", action="store_true", help="re-run every --interval seconds until Ctrl+C")
    p.add_argument("--interval", type=int, default=30, help="seconds between checks in --watch mode")
    return p.parse_args()


async def main() -> None:
    args = parse_args()
    if not args.watch:
        await _run_once()
        return
    try:
        while True:
            await _run_once()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    asyncio.run(main())
