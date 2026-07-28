import httpx
from app.config import get_settings
u = get_settings().open_meteo_archive_url
V = "precipitation_sum,temperature_2m_mean,temperature_2m_min,temperature_2m_max,snowfall_sum"
lats = [34.80 + 0.01 * i for i in range(20)]
lons = [72.90 + 0.01 * i for i in range(20)]
for n in (2, 5, 10, 20):
    for (s, e, label) in (("2006-01-01", "2026-07-26", "20y"), ("2020-01-01", "2026-07-26", "6y"), ("2024-01-01", "2026-07-26", "2y")):
        p = {"latitude": ",".join(str(x) for x in lats[:n]),
             "longitude": ",".join(str(x) for x in lons[:n]),
             "start_date": s, "end_date": e, "daily": V, "timezone": "UTC"}
        try:
            r = httpx.get(u, params=p, timeout=180)
            msg = "OK" if r.status_code == 200 else r.text[:120]
        except Exception as ex:
            msg = "EXC " + type(ex).__name__
        print(f"n={n:>2} {label:>4} -> {msg}")
