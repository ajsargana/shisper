import json
from pathlib import Path

O = Path("/srv/app/scripts/landslide_training/output")
c = json.loads((O / "kkh172_hma_rows_rain_on_snow.json").read_text())
s = json.loads((O / "slides2023_hma_rows_rain_on_snow.json").read_text())
print("calib rows:", len(c), " slides2023 rows:", len(s))

TRIG = ["rainfall_7d", "monthly_rainfall_anomaly", "soil_moisture", "freeze_thaw_frequency",
        "rain_on_snow_score", "seismic_activity", "slope_stability_factor"]
print("\navailability of TRIGGER factors already extracted per point:")
print("%-28s %10s %12s" % ("factor", "calib", "slides2023"))
for f in TRIG:
    a = 100 * sum(1 for r in c if r.get(f) is not None) / len(c)
    b = 100 * sum(1 for r in s if r.get(f) is not None) / len(s)
    print("%-28s %9.0f%% %11.0f%%" % (f, a, b))

pos = [r for r in c if r["label"] == 1]
neg = [r for r in c if r["label"] == 0]
print("\nmonthly_rainfall_anomaly -- ALREADY relative to each site's own climatology:")
for nm, rs in (("calib POS", pos), ("calib NEG", neg), ("slides2023", s)):
    v = sorted(r["monthly_rainfall_anomaly"] for r in rs if r.get("monthly_rainfall_anomaly") is not None)
    if v:
        print("   %-12s n=%3d  p25=%8.1f  median=%8.1f  p75=%8.1f" %
              (nm, len(v), v[len(v) // 4], v[len(v) // 2], v[3 * len(v) // 4]))

print("\nrain_on_snow_score:")
for nm, rs in (("calib POS", pos), ("calib NEG", neg), ("slides2023", s)):
    v = sorted(r["rain_on_snow_score"] for r in rs if r.get("rain_on_snow_score") is not None)
    if v:
        print("   %-12s n=%3d  median=%6.1f  p75=%6.1f  p90=%6.1f  share>0: %.0f%%" %
              (nm, len(v), v[len(v) // 2], v[3 * len(v) // 4], v[int(len(v) * .9)],
               100 * sum(1 for x in v if x > 0) / len(v)))

print("\nfreeze_thaw_frequency (active-layer thaw depth, m):")
for nm, rs in (("calib POS", pos), ("calib NEG", neg), ("slides2023", s)):
    v = sorted(r["freeze_thaw_frequency"] for r in rs if r.get("freeze_thaw_frequency") is not None)
    if v:
        print("   %-12s n=%3d  median=%6.2f  p75=%6.2f" % (nm, len(v), v[len(v) // 2], v[3 * len(v) // 4]))
