import httpx
from app.config import get_settings
u = get_settings().open_meteo_archive_url
tests = [
    ("1loc 2020 precip", {"latitude": 34.8, "longitude": 72.9, "start_date": "2020-01-01", "end_date": "2020-12-31", "daily": "precipitation_sum", "timezone": "UTC"}),
    ("1loc allvars", {"latitude": 34.8, "longitude": 72.9, "start_date": "2020-01-01", "end_date": "2020-12-31", "daily": "precipitation_sum,temperature_2m_mean,temperature_2m_min,temperature_2m_max,snowfall_sum", "timezone": "UTC"}),
    ("1loc end=2026-07-26", {"latitude": 34.8, "longitude": 72.9, "start_date": "2006-01-01", "end_date": "2026-07-26", "daily": "precipitation_sum", "timezone": "UTC"}),
    ("1loc end=2025-12-31", {"latitude": 34.8, "longitude": 72.9, "start_date": "2006-01-01", "end_date": "2025-12-31", "daily": "precipitation_sum", "timezone": "UTC"}),
    ("2loc", {"latitude": "34.8,34.81", "longitude": "72.9,72.95", "start_date": "2020-01-01", "end_date": "2020-12-31", "daily": "precipitation_sum", "timezone": "UTC"}),
]
for label, p in tests:
    try:
        r = httpx.get(u, params=p, timeout=90)
        print(label, "->", r.status_code, ("OK" if r.status_code == 200 else r.text[:160]))
    except Exception as e:
        print(label, "-> EXC", type(e).__name__, str(e)[:80])
