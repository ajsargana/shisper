"""Sanity-check the corridor trigger history before anything is built on it."""
import gzip
import json
from collections import defaultdict
from pathlib import Path

D = Path("/srv/app/scripts/landslide_training/output/corridor_history")
csv = D / "corridor_daily_trigger_history.csv.gz"
clim = json.loads((D / "corridor_segment_climatology.json").read_text())

rows = 0
segs = set()
dates = set()
missing_precip = 0
rain7 = []
by_year = defaultdict(int)
with gzip.open(csv, "rt", encoding="utf-8") as fh:
    hdr = fh.readline().strip().split(",")
    ix = {n: i for i, n in enumerate(hdr)}
    for line in fh:
        p = line.rstrip("\n").split(",")
        rows += 1
        segs.add(p[ix["segment_code"]])
        d = p[ix["date"]]
        dates.add(d)
        by_year[d[:4]] += 1
        if p[ix["precip_mm"]] == "":
            missing_precip += 1
        v = p[ix["rain_7d"]]
        if v:
            rain7.append(float(v))

print(f"rows={rows}  segments={len(segs)}  distinct dates={len(dates)}")
print(f"date range {min(dates)} .. {max(dates)}")
print(f"missing precip cells: {missing_precip} ({100*missing_precip/rows:.2f}%)")
print(f"rain_7d: n={len(rain7)} min={min(rain7):.1f} mean={sum(rain7)/len(rain7):.1f} max={max(rain7):.1f}")
print(f"years covered: {len(by_year)} ({min(by_year)}..{max(by_year)})")
print(f"rows per segment: {rows/len(segs):.0f}")

print(f"\nclimatology entries: {len(clim)}")
cells = {(c["grid_lat"], c["grid_lon"]) for c in clim.values()}
print(f"distinct grid cells referenced: {len(cells)}")
share = {c["segments_sharing_cell"] for c in clim.values()}
print(f"segments-sharing-cell values: {sorted(share)}")

k = sorted(clim)[0]
c = clim[k]
print(f"\nexample: {k}")
print(f"   grid=({c['grid_lat']},{c['grid_lon']}) shared by {c['segments_sharing_cell']} segments, {c['n_days']} days")
print(f"   rain7d mean={c['rain7d_mean']} p50={c['rain7d_p50']} p90={c['rain7d_p90']} "
      f"p95={c['rain7d_p95']} p99={c['rain7d_p99']} max={c['rain7d_max']}")
print(f"   monthly rain7d mean: {c['monthly_rain7d_mean']}")

# do distinct cells actually have DIFFERENT climatology (i.e. dedup didn't flatten real variation)?
per_cell = {}
for c in clim.values():
    per_cell[(c["grid_lat"], c["grid_lon"])] = c["rain7d_p95"]
print(f"\np95 rain7d across the {len(per_cell)} cells: {sorted(per_cell.values())}")
