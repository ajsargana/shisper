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

near = [r for r in rows if r["d"] < 25]
far = [r for r in rows if r["d"] >= 75]
pos = [r for r in calib if r["label"] == 1]
neg = [r for r in calib if r["label"] == 0]


def m(rs, f):
    v = [r[f] for r in rs if r.get(f) is not None]
    return sum(v) / len(v) if v else float("nan")


print("%-30s %9s %9s | %9s %9s" % ("factor", "near<25km", "far>=75km", "calibPOS", "calibNEG"))
print("-" * 74)
for f in ["historical_landslide_density", "rainfall_7d", "monthly_rainfall_anomaly", "slope",
          "soil_moisture", "distance_to_fault_km", "road_proximity_km", "relative_relief",
          "twi", "seismic_activity", "terrain_roughness"]:
    print("%-30s %9.2f %9.2f | %9.2f %9.2f" % (f, m(near, f), m(far, f), m(pos, f), m(neg, f)))

print()
print("far n=%d  near n=%d" % (len(far), len(near)))
zf = sum(1 for r in far if (r.get("historical_landslide_density") or 0) == 0)
zn = sum(1 for r in near if (r.get("historical_landslide_density") or 0) == 0)
print("density==0: far %d/%d, near %d/%d" % (zf, len(far), zn, len(near)))
zp = sum(1 for r in pos if (r.get("historical_landslide_density") or 0) == 0)
zg = sum(1 for r in neg if (r.get("historical_landslide_density") or 0) == 0)
print("density==0 in calibration: positives %d/%d, negatives %d/%d" % (zp, len(pos), zg, len(neg)))
