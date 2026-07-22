#!/usr/bin/env python
"""Reads feature_combination_search.py's JSONL checkpoint (safe to run at
any point, even mid-search) and prints top combinations per model by AUC,
recall, and lowest ambiguous%."""

import json
from pathlib import Path

CHECKPOINT_PATH = Path(__file__).parent / "output" / "feature_combination_search_v3.jsonl"


def main() -> None:
    by_model: dict[str, list[dict]] = {}
    for line in CHECKPOINT_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        by_model.setdefault(entry["model"], []).append(entry)

    for model_name, combos in by_model.items():
        print(f"\n{model_name}: {len(combos)} combinations evaluated so far")

    for model_name, combos in by_model.items():
        print(f"\n=== {model_name}: top 5 by AUC ===")
        for c in sorted(combos, key=lambda c: -(c["auc"] or 0))[:5]:
            print(f"  n={c['total_factors']:2d} AUC={c['auc']:.3f} recall={c['recall']:.3f} ambiguous%={c['ambiguous_pct']:.0f}%  +{c['optional_factors']}")

        print(f"=== {model_name}: top 5 by recall ===")
        for c in sorted(combos, key=lambda c: (-(c["recall"] or 0), -(c["auc"] or 0)))[:5]:
            print(f"  n={c['total_factors']:2d} AUC={c['auc']:.3f} recall={c['recall']:.3f} ambiguous%={c['ambiguous_pct']:.0f}%  +{c['optional_factors']}")

        print(f"=== {model_name}: top 5 by lowest ambiguous% ===")
        for c in sorted(combos, key=lambda c: c["ambiguous_pct"])[:5]:
            print(f"  n={c['total_factors']:2d} AUC={c['auc']:.3f} recall={c['recall']:.3f} ambiguous%={c['ambiguous_pct']:.0f}%  +{c['optional_factors']}")


if __name__ == "__main__":
    main()
