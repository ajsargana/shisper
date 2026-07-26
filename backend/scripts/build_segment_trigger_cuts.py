#!/usr/bin/env python
"""Persist each corridor segment's own rain_7d percentile cuts into its AOI config.

The adopted trigger is relative: a segment alarms when its 7-day rainfall is
unusual *for that segment*. Computing that at request time would mean loading a
21-year daily series per segment on every hazard recalc, so instead the cuts are
precomputed here from `corridor_daily_trigger_history.csv.gz` (104 segments x
7506 days of real Open-Meteo/ERA5 daily rainfall, 2006-01-07..2026-07-26) and
stored on `aoi.config_snapshot["landslide_relative_trigger"]`.

Only the percentiles the grades actually use are stored (90, 97) plus a few for
auditing (50, 75, 95, 99). `relative_trigger._percentile_of` never interpolates
beyond them.

Idempotent: re-running recomputes and overwrites the same key.
"""

import asyncio
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from app.db.models import AOI
from app.db.session import get_sessionmaker

HIST = Path(__file__).resolve().parent / "landslide_training" / "output" / "corridor_history"
CSV = HIST / "corridor_daily_trigger_history.csv.gz"
CUT_PERCENTILES = (50, 75, 90, 95, 97, 99)
MIN_DAYS = 3000  # a segment with a short record gets no cuts rather than noisy ones


def load_rain7d() -> dict[str, list[float]]:
    series: dict[str, list[float]] = defaultdict(list)
    with gzip.open(CSV, "rt") as f:
        for row in csv.DictReader(f):
            v = row.get("rain_7d")
            if v:
                series[row["segment_code"]].append(float(v))
    return series


async def main() -> None:
    # The history archive lives with the training outputs on the host, while the
    # DB is only reachable from inside the container, so the two halves can be
    # run separately: `--emit-only` computes the cuts wherever the archive is,
    # and `--from-json` loads a previously computed set straight into the DB.
    args = sys.argv[1:]
    if "--from-json" in args:
        cuts_by_segment = json.loads(Path(args[args.index("--from-json") + 1]).read_text())
        print(f"loaded precomputed cuts for {len(cuts_by_segment)} segments")
        await _persist(cuts_by_segment, {})
        return

    series = load_rain7d()
    print(f"segments with a daily record: {len(series)}")

    cuts_by_segment = {}
    for code, vals in series.items():
        if len(vals) < MIN_DAYS:
            print(f"  skipping {code}: only {len(vals)} days")
            continue
        arr = np.array(vals, dtype=float)
        cuts_by_segment[code] = {str(p): round(float(np.percentile(arr, p)), 2) for p in CUT_PERCENTILES}

    sample = sorted(cuts_by_segment)[0]
    print(f"example cuts ({sample}): {cuts_by_segment[sample]}")
    p90s = [c["90"] for c in cuts_by_segment.values()]
    p97s = [c["97"] for c in cuts_by_segment.values()]
    print(f"p90 cut across segments: {min(p90s):.1f} .. {max(p90s):.1f} mm  (median {np.median(p90s):.1f})")
    print(f"p97 cut across segments: {min(p97s):.1f} .. {max(p97s):.1f} mm  (median {np.median(p97s):.1f})")
    print("(the spread is the whole point -- a single absolute cut cannot serve both ends)")

    out = HIST / "segment_trigger_cuts.json"
    out.write_text(json.dumps(cuts_by_segment, indent=2))
    print(f"wrote {out}")
    if "--emit-only" in args:
        return
    await _persist(cuts_by_segment, {c: len(v) for c, v in series.items()})


async def _persist(cuts_by_segment: dict, n_days: dict) -> None:
    sm = get_sessionmaker()
    async with sm() as db:
        aois = (await db.execute(select(AOI).where(AOI.code.in_(list(cuts_by_segment))))).scalars().all()
        n = 0
        for aoi in aois:
            snap = dict(aoi.config_snapshot or {})
            snap["landslide_relative_trigger"] = {
                "rain7d_cuts_mm": cuts_by_segment[aoi.code],
                "source": "corridor_daily_trigger_history.csv.gz",
                "n_days": n_days.get(aoi.code),
                "span": "2006-01-07..2026-07-26",
            }
            aoi.config_snapshot = snap
            flag_modified(aoi, "config_snapshot")
            n += 1
        await db.commit()
        print(f"wrote cuts onto {n} AOIs")


if __name__ == "__main__":
    asyncio.run(main())
