import json, math
from pathlib import Path
from scripts.landslide_training.fit_model import FACTOR_NAMES

rows = [json.loads(l) for l in Path("scripts/landslide_training/output/slides2023_hma_rows.jsonl").read_text().splitlines() if l.strip()]
calib = json.loads(Path("scripts/landslide_training/output/kkh172_hma_rows_rain_on_snow.json").read_text())
clat = [r["lat"] for r in calib]; clon = [r["lon"] for r in calib]


def hav(a, b, c, d):
    R = 6371; p = math.radians
    x = math.sin(p(c - a) / 2) ** 2 + math.cos(p(a)) * math.cos(p(c)) * math.sin(p(d - b) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(x))


for r in rows:
    r["d"] = min(hav(r["lat"], r["lon"], la, lo) for la, lo in zip(clat, clon))
near = [r for r in rows if r["d"] < 75]
far = [r for r in rows if r["d"] >= 75]

print("%-30s %10s %10s %10s" % ("factor", "near(18)", "far(8)", "calib(172)"))
print("-" * 64)
for f in FACTOR_NAMES:
    an = 100.0 * sum(1 for r in near if r.get(f) is not None) / len(near)
    af = 100.0 * sum(1 for r in far if r.get(f) is not None) / len(far)
    ac = 100.0 * sum(1 for r in calib if r.get(f) is not None) / len(calib)
    flag = "  <<<" if an < 100 or af < 100 else ""
    print("%-30s %9.0f%% %9.0f%% %9.0f%%%s" % (f, an, af, ac, flag))
