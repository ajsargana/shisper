import json, math
from pathlib import Path

rep = json.loads(Path("scripts/score_slides2023_allmodels.json").read_text())
pts = rep["points"]
rows = {json.loads(l)["point_id"]: json.loads(l)
        for l in Path("scripts/landslide_training/output/slides2023_hma_rows.jsonl").read_text().splitlines() if l.strip()}
calib = json.loads(Path("scripts/landslide_training/output/kkh172_hma_rows_rain_on_snow.json").read_text())
clat = [r["lat"] for r in calib]; clon = [r["lon"] for r in calib]


def hav(a, b, c, d):
    R = 6371; p = math.radians
    x = math.sin(p(c - a) / 2) ** 2 + math.cos(p(a)) * math.cos(p(c)) * math.sin(p(d - b) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(x))


CRITICAL = ["road_proximity_km", "distance_to_fault_km", "toe_erosion_proxy"]
for q in pts:
    r = rows[f"slide_{q['sno']}"]
    q["dist_km"] = min(hav(q["lat"], q["lon"], la, lo) for la, lo in zip(clat, clon))
    q["nmiss"] = sum(1 for f in CRITICAL if r.get(f) is None)

valid = [q for q in pts if q["nmiss"] == 0]
degr = [q for q in pts if q["nmiss"] > 0]


def rec(g, k):
    return "%d/%d" % (sum(q[k] for q in g), len(g))


print("=== 26 known real landslides, scored on real HMA-8m per-point factors ===\n")
print("%-38s %8s %8s %8s" % ("subset", "L2", "GB", "RF"))
print("-" * 66)
print("%-38s %8s %8s %8s" % ("ALL points", rec(pts, "l2_flag"), rec(pts, "gb_flag"), rec(pts, "rf_flag")))
print("%-38s %8s %8s %8s" % ("VALID inputs (all layers present)", rec(valid, "l2_flag"), rec(valid, "gb_flag"), rec(valid, "rf_flag")))
print("%-38s %8s %8s %8s" % ("DEGRADED inputs (layers missing)", rec(degr, "l2_flag"), rec(degr, "gb_flag"), rec(degr, "rf_flag")))

print("\nvalid n=%d (mean dist %.0f km), degraded n=%d (mean dist %.0f km)" % (
    len(valid), sum(q["dist_km"] for q in valid) / len(valid),
    len(degr), sum(q["dist_km"] for q in degr) / len(degr)))

print("\n=== L2 recall on the VALID subset vs its cutoff (deployed 'elevated' ~= 50) ===")
for t in [50, 45, 40, 35, 30]:
    print("   L2 >= %2d : %2d/%d" % (t, sum(1 for q in valid if q["l2_score"] >= t), len(valid)))

print("\n=== DEGRADED points: how many inputs were missing ===")
for q in sorted(degr, key=lambda x: x["dist_km"]):
    print("   #%-3s %-28s %4.0f km  missing=%d  L2=%.0f GB=%.2f RF=%.2f" % (
        q["sno"], (q["location"] or "")[:28], q["dist_km"], q["nmiss"], q["l2_score"], q["gb_prob"], q["rf_prob"]))

print("\n=== VALID subset, missed by ALL three (true model misses) ===")
for q in sorted(valid, key=lambda x: x["l2_score"]):
    if q["agree"] == 0:
        r = rows[f"slide_{q['sno']}"]
        print("   #%-3s %-28s L2=%.0f GB=%.2f RF=%.2f | slope=%.0f rain7d=%.1f dens=%.0f" % (
            q["sno"], (q["location"] or "")[:28], q["l2_score"], q["gb_prob"], q["rf_prob"],
            r.get("slope") or -1, r.get("rainfall_7d") or -1, r.get("historical_landslide_density") or -1))
