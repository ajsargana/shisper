import json, math
from pathlib import Path

rows = [json.loads(l) for l in Path("scripts/landslide_training/output/slides2023_hma_rows.jsonl").read_text().splitlines() if l.strip()]
calib = json.loads(Path("scripts/landslide_training/output/kkh172_hma_rows_rain_on_snow.json").read_text())
clat = [r["lat"] for r in calib]; clon = [r["lon"] for r in calib]


def hav(a, b, c, d):
    R = 6371; p = math.radians
    x = math.sin(p(c - a) / 2) ** 2 + math.cos(p(a)) * math.cos(p(c)) * math.sin(p(d - b) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(x))


for r in rows:
    r["d"] = min(hav(r["lat"], r["lon"], la, lo) for la, lo in zip(clat, clon))

print("per-point input validity (regional layers: faults/roads/rivers ingested around KKH only)")
print("%-4s %-26s %7s %8s %8s %8s %8s %7s" % ("#", "location", "dist_km", "fault_km", "road_km", "toe", "rain7d", "slope"))
print("-" * 90)
for r in sorted(rows, key=lambda x: x["d"]):
    def g(f, fmt="%8.2f"):
        v = r.get(f)
        return "     nan" if v is None else fmt % v
    print("%-4s %-26s %7.0f %s %s %s %s %s" % (
        r.get("sno"), (r.get("location") or "")[:26], r["d"],
        g("distance_to_fault_km"), g("road_proximity_km"), g("toe_erosion_proxy"),
        g("rainfall_7d"), g("slope", "%7.1f")))

far = [r for r in rows if r["d"] >= 75]
print()
print("FAR points (>=75km), n=%d -- input coverage:" % len(far))
for f in ["distance_to_fault_km", "road_proximity_km", "toe_erosion_proxy", "drainage_density",
          "historical_landslide_density", "vegetation_loss", "bare_soil_index", "insar_deformation"]:
    miss = sum(1 for r in far if r.get(f) is None)
    print("   %-30s missing %d/%d" % (f, miss, len(far)))
