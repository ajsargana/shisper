#!/usr/bin/env python
"""Progress check for feature_combination_search_v4.py's background run.

Reads only the checkpoint JSONL (never touches the running job), so it's safe
to run as often as you like while the search proceeds. Reports completion vs
the known total, per-model breakdown, a rough rate/ETA from the checkpoint's
own timestamps, and the current leaderboard -- with the answer the run exists
to settle: does `rain_on_snow_score` survive into the best models independent
of `rainfall_7d`?

Run: `python scripts/landslide_training/check_combination_search_progress.py`
(optionally `--top 20`)."""

import argparse
import json
import os
import time
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
CHECKPOINT_PATH = OUTPUT_DIR / "feature_combination_search_v4.jsonl"
LOG_PATH = OUTPUT_DIR / "feature_combination_search_v4.log"

N_OPTIONAL = 14
N_MODELS = 3
TOTAL_FITS = (2 ** N_OPTIONAL) * N_MODELS  # 49152


def _load() -> list[dict]:
    if not CHECKPOINT_PATH.exists():
        return []
    out = []
    for line in CHECKPOINT_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            # last line can be mid-write; ignore it, it'll be counted next check
            continue
    return out


def _fmt_eta(seconds: float) -> str:
    if seconds <= 0 or seconds != seconds:  # nan guard
        return "?"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    entries = _load()
    done = len(entries)
    pct = 100.0 * done / TOTAL_FITS if TOTAL_FITS else 0.0

    print(f"checkpoint: {CHECKPOINT_PATH.name}")
    print(f"progress:   {done:,} / {TOTAL_FITS:,} fits  ({pct:.1f}%)")

    # Per-model breakdown.
    by_model: dict[str, int] = {}
    for e in entries:
        by_model[e["model"]] = by_model.get(e["model"], 0) + 1
    combos_per_model = 2 ** N_OPTIONAL
    for model, cnt in sorted(by_model.items()):
        print(f"  {model:18s} {cnt:,} / {combos_per_model:,}")

    # Rate / ETA from the checkpoint file's own age (first write -> now).
    if done and CHECKPOINT_PATH.exists():
        elapsed = time.time() - os.path.getctime(CHECKPOINT_PATH)
        rate = done / elapsed if elapsed > 0 else 0.0
        remaining = (TOTAL_FITS - done) / rate if rate > 0 else float("nan")
        age = time.time() - os.path.getmtime(CHECKPOINT_PATH)
        print(f"rate:       {rate:.0f} fits/s   elapsed {_fmt_eta(elapsed)}   eta ~{_fmt_eta(remaining)}")
        state = "RUNNING" if age < 30 else f"STALLED? (no write for {int(age)}s)"
        print(f"last write: {age:.0f}s ago  -> {state}")

    scored = [e for e in entries if e.get("auc") is not None]
    if not scored:
        print("\nno AUC-scored combinations yet")
        return
    scored.sort(key=lambda e: e["auc"], reverse=True)

    print(f"\n=== top {args.top} by CV AUC ===")
    for e in scored[: args.top]:
        ros = "rain_on_snow_score" in e["optional_factors"]
        print(f"  AUC={e['auc']:.3f} recall={e['recall']:.3f} n={e['total_factors']:2d} "
              f"{e['model']:18s} {'[+ROS]' if ros else '     '} {e['optional_factors']}")

    # The independence question: best with vs best without rain_on_snow.
    with_ros = [e for e in scored if "rain_on_snow_score" in e["optional_factors"]]
    without_ros = [e for e in scored if "rain_on_snow_score" not in e["optional_factors"]]
    print("\n=== rain_on_snow_score contribution ===")
    if with_ros:
        b = with_ros[0]
        print(f"  best WITH ROS:    AUC={b['auc']:.3f} ({b['model']}, {b['total_factors']} factors)")
    if without_ros:
        b = without_ros[0]
        print(f"  best WITHOUT ROS: AUC={b['auc']:.3f} ({b['model']}, {b['total_factors']} factors)")
    if with_ros and without_ros:
        delta = with_ros[0]["auc"] - without_ros[0]["auc"]
        print(f"  delta (best-with - best-without): {delta:+.3f}")
    ros_in_topN = sum(1 for e in scored[: args.top] if "rain_on_snow_score" in e["optional_factors"])
    print(f"  ROS present in {ros_in_topN}/{args.top} leaderboard rows")


if __name__ == "__main__":
    main()
