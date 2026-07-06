# Shisper Lake Platform — Architecture (v1)

Event-driven digital twin / GLOF early-warning backend for Shisper Lake, Gilgit-Baltistan, Pakistan. This document describes the system as actually built and verified against live data, including a few deliberate deviations from the original plan where reality (real APIs, real dependency ecosystems, real terrain) argued for a different choice.

## 1. Scope

v1 is the backend core: event engine, PostGIS schema, ingestion adapters, classical remote-sensing analysis plugins, the GLOF risk engine, a REST/WebSocket API, and a minimal Cesium debug viewer. It is **not** the full digital-twin frontend (layer manager, split-view, simulation UI) described in the original product spec — that's explicitly out of scope for this pass.

Shisper Lake is the first configured AOI (`config/aois/shisper_lake.yaml`), not a special case in code. Onboarding a second lake means adding a sibling YAML + boundary GeoJSON and calling `POST /admin/aois/reload`.

## 2. Repository layout

```
shisper/
├── docker-compose.yml
├── config/aois/                  # per-AOI YAML + boundary GeoJSON
├── backend/app/
│   ├── main.py                   # FastAPI app factory
│   ├── config.py                 # pydantic-settings
│   ├── db/models/                # SQLAlchemy models, one file per table group
│   ├── events/                   # types.py, registry.py, bus.py, pubsub.py
│   ├── plugins/                  # base.py, registry.py, bootstrap.py, one dir per plugin
│   ├── ingestion/                # one module per data source
│   ├── api/routes/                # aoi, admin, plugins, risk, metrics, ws
│   ├── worker/main.py            # arq WorkerSettings
│   └── core/                     # logging, geo (CRS/window helpers), raster_io, aoi_loader
├── backend/tests/{unit,integration}/
└── viewer/                       # static Cesium debug page (no build step)
```

## 3. Event engine

**arq** (Redis-backed async task queue) plus Redis Pub/Sub for the WebSocket fan-out — chosen over Celery (heavyweight, sync-first) and raw Redis Streams (would mean hand-rolling retry/ack logic arq already provides).

- `events/types.py` — `EventType` enum (dotted names like `scene.sentinel2.ingested`) and a single generic `EventPayload` (aoi_id, occurred_at, data dict) rather than one pydantic class per event type.
- `events/registry.py` — `@on_event(EventType.X)` decorator registers arq handler functions; `registered_handlers()` feeds the worker's function list.
- `events/bus.py` — `publish_event()` is the one mechanism every chain flows through: inserts an `event_log` row, enqueues an arq job per registered handler, and for alert-worthy types (`risk.glof.threshold_crossed`, `seismic.event.detected`) also publishes to the `ws:alerts` Redis channel.

Chains propagate by each handler calling `publish_event()` at the end of its work — there's no central orchestrator. The proven chain for a new Sentinel-2 scene:

```
poll_sentinel_stac (cron)
  → scene.sentinel2.ingested
    → cloud_mask                      → raster.cloud_mask.completed
      → water_segmentation            → raster.water_segmentation.completed
        → lake_metrics                → metrics.lake.recalculated
        → change_detection            → raster.change_detection.completed
    → snow_segmentation (parallel)    → metrics.snow.recalculated
    → vegetation_index (parallel)     → raster.vegetation_index.completed
  → glof_risk_engine (on lake/snow/weather/seismic/hydrology events)
    → risk.glof.recalculated
    → risk.glof.threshold_crossed (only on tier change) → ws:alerts
```

## 4. Database

PostgreSQL + PostGIS, 19 tables (see `backend/app/db/models/`). Raster files live on disk (`/data/{aoi_code}/...`), referenced by `file_path` — not PostGIS raster type, since all raster math happens in rasterio/numpy and files are large; keeps a later swap to S3/MinIO simple.

Migrations: `alembic/versions/0001_initial_schema.py` is a baseline migration that calls `Base.metadata.create_all()` rather than hand-written `op.create_table()` calls, since it's the first revision with nothing to diff against. **Once this is deployed anywhere persistent, switch to real `alembic revision --autogenerate` diffs for subsequent schema changes** — don't keep editing 0001.

## 5. Plugin architecture

`plugins/base.py` defines `PluginStatus` (implemented/stub), `PluginResult`, and the `AnalysisPlugin` ABC. Stub plugins always return `status="stub"` with an explanatory message — never a fabricated number. `GET /plugins` reports every plugin's status.

| Plugin | Status | What it does |
|---|---|---|
| `cloud_mask` | implemented | Sentinel-2 SCL classes → boolean mask, brightness fallback |
| `water_segmentation` | implemented | NDWI + Otsu (floored at 0.0) → lake polygon nearest the seed point |
| `snow_segmentation` | implemented | NDSI > 0.4 → snow mask + coverage over the whole AOI |
| `vegetation_index` | implemented | NDVI raster (supporting layer) |
| `change_detection` | implemented | Pixel diff between consecutive water masks → gained/lost area |
| `lake_metrics` | implemented | Area/perimeter/centroid from the polygon + area-volume scaling estimate |
| `dem_hydrology` | implemented | D8 slope/aspect/flow direction/accumulation/watershed/streams — **hand-implemented in numpy/scipy**, not richdem/pysheds (see §7) |
| `glof_risk_engine` | implemented | Weighted, explainable GLOF risk score (§6) |
| `glacier_velocity_estimation` | stub | needs repeat-pass offset tracking |
| `rockfall_detection` | stub | needs a trained detector / high-res repeat imagery |
| `landslide_detection` | stub | needs a labeled landslide inventory |
| `moraine_stability_assessment` | stub | needs geotechnical survey data or a validated InSAR proxy |
| `ice_avalanche_detection` | stub | needs high-cadence change detection |
| `infrastructure_object_detection` | stub | needs higher-res imagery + a trained detector |

## 6. GLOF risk engine

Heuristic weighted scoring, **not** a physically-calibrated model (no historical GLOF event data exists for this lake to fit against). Every factor's raw value, normalization, weight, and contribution is stored in `risk_factor_contributions` — this is what makes a score like "45/100, moderate, 50% confidence" mean something: it tells you 5 of 8 intended factors are actually instrumented, not that the model is half-broken.

```
score = 100 * Σ(weight_i * normalized_i for available i) / Σ(weight_i for available i)
confidence_pct = 100 * Σ(weight_i for available i) / Σ(weight_i for all i)
```

v1 real factors: `lake_area_growth_rate` (from `lake_metrics`), `rainfall_intensity` (Open-Meteo, mm/24h), `snowmelt_rate` (temperature + snow-cover-decrease proxy — not a physical melt model), `seismic_activity` (USGS events, magnitude/distance/time decayed), `slope_instability` (DEM-derived mean slope near the lake). Stub-backed: `glacier_velocity_anomaly`, `rockfall_activity`, `moraine_stability_index` — always `available=false` with a weight, so `confidence_pct` reflects them correctly.

A `risk.glof.threshold_crossed` event + `alerts` row fires only when the risk **tier** changes (not on every micro-fluctuation), verified live over the WebSocket.

## 7. Deviations from the original plan (and why)

These are real engineering decisions made when the plan's assumptions didn't survive contact with actual dependency ecosystems or actual terrain data:

- **DEM hydrology: hand-implemented, not richdem/pysheds.** `richdem` has no wheel past Python 3.7 and pins `numpy<2`; `pysheds` pulls in `numba==0.53.1`→`llvmlite==0.36.0`, neither of which builds on Python 3.12. D8 flow direction/accumulation/watershed delineation/stream extraction are well-established textbook algorithms (O'Callaghan & Mark 1984, Horn 1981) — reimplemented directly in numpy/scipy in `plugins/dem_hydrology/core.py`, validated against the real Shisper Lake DEM (mean slope ~49°, watershed area ~0.43 km², both physically plausible for this terrain).
- **Lake volume: area-volume power-law scaling, not DEM-margin bathymetry.** `V = 0.104 * A^1.42` (Huggel et al. 2002 / Cook & Quincey 2015) is the real, citable empirical method used in the GLOF literature specifically because bathymetric surveys are rarely available — a better-justified choice than an invented DEM-margin heuristic.
- **Pour-point snapping was necessary, not optional.** The AOI's hand-placed `lake_seed_point` doesn't land exactly on the DEM's extracted drainage cell; `snap_to_stream()` finds the nearest high-accumulation cell within a search radius before delineating the watershed. Without it, the naive pour point produced a watershed of ~740 m² instead of the physically sensible ~0.43 km².
- **Water segmentation needed a tight window + a threshold floor + a cloud-fraction quality gate**, discovered empirically against real scenes: a valley-wide Otsu threshold merged the lake with the adjacent Hunza river into one connected blob (confirmed: a single polygon with area 10.7M m² and perimeter 219km). The fix was threefold — window the read to a small buffer around the lake seed point (`lake_window_radius_m` in AOI config), floor the Otsu threshold at McFeeters' standard 0.0 cutoff, and reject observations where cloud cover over the lake window exceeds 10% (cloud sitting directly over the lake fragments the polygon into slivers rather than shrinking it cleanly). After these fixes, three cloud-clear real scenes gave a self-consistent 2.9–4.1 km² lake area over five weeks; two cloudy scenes were correctly rejected rather than corrupting the series.
- **Sentinel-2/1 primary source is the free AWS `earth-search` STAC catalog, not Copernicus Data Space Ecosystem.** No credentials needed, so the full ingestion→segmentation→metrics→risk chain runs on real live imagery today. CDSE is coded as a secondary/future source (§9) with a genuine, live-tested catalog search — but registers scenes as `pending_credentials` and does not process them further, since CDSE requires an authenticated download of the whole `.SAFE` product to get at the bands.
- **Docker build is broken on this host** (a nested-container apparmor/runc interaction — confirmed with a trivial `RUN echo` in a throwaway image; every `docker build` RUN step fails identically regardless of what it runs). Backend/worker use the stock `python:3.12-slim`/`nginx:alpine` images directly with dependency installation moved into the container's startup `command:` (via `uv`, not plain `pip`, since plain pip's resolver took several minutes backtracking on `earthaccess`'s dependency chain where `uv` took ~10 seconds). Switch back to `build: ./backend` once the host's Docker build path is fixed — the Dockerfile is kept for that.

## 8. Deployment

`docker compose up -d`: `postgis` (PostGIS 16-3.4), `redis` (7-alpine), `backend` (FastAPI + uvicorn --reload), `worker` (arq, hosts all `cron_jobs` — no separate scheduler container), `viewer` (nginx serving the static Cesium page). Only `backend` (mapped to host port 8001 — 8000 was already in use by an unrelated service on the dev host) and `viewer` (8080) are published.

First-time setup: `alembic upgrade head`, then `POST /admin/aois/reload` to load `shisper_lake.yaml` into the `aois` table.

## 9. Ingestion sources

| Source | Status | Notes |
|---|---|---|
| Open-Meteo | live | forecast + archive, hourly cron, no key |
| USGS Earthquake | live | FDSN query, 15-min cron, no key |
| Copernicus DEM GLO-30 | live | AWS Open Data, no key, on-demand not cron (boundary doesn't change) |
| Sentinel STAC (`earth-search`) | live | free AWS-hosted Sentinel-2/1 COGs, 6h cron — primary satellite source |
| Copernicus Data Space Ecosystem | degraded | real catalog search works with no auth (live-verified); download needs `CDSE_CLIENT_ID`/`SECRET` — ask the user when actually wiring in the authenticated download + band extraction |
| NASA Earthdata (CMR) | degraded | real CMR granule search works with no auth (live-verified against HLS Landsat + MOD10A1); download needs `EARTHDATA_USERNAME`/`PASSWORD` |

## 10. Known limitations / follow-ups

- `active_aois_for_source` / scene-ingestion dedup has a TOCTOU race if two ingestion triggers for the same source run concurrently (observed when a `run_at_startup` cron collided with a manual admin trigger during development) — harmless today (single scheduled trigger at a time in normal operation) but worth an `ON CONFLICT DO NOTHING` hardening pass before running concurrent triggers routinely.
- The Cesium viewer (`viewer/`) was verified via static file serving, JS syntax checking, and direct API-shape verification against live data — **not** in an actual browser. Headless Chrome segfaults in this dev environment (same class of sandbox restriction as the Docker build issue), so visual confirmation is still needed before considering it fully done.
- `lake_seed_point` and the AOI boundary are hand-placed approximations (documented in the config files) — refine by manual digitization against real imagery before treating outputs as anything more than a v1 approximation.

## 11. Verification

```
docker compose up -d
docker compose exec backend alembic upgrade head
curl -X POST localhost:8001/admin/aois/reload
curl -X POST localhost:8001/admin/ingest/open-meteo/run-now
curl -X POST localhost:8001/admin/ingest/usgs/run-now
curl -X POST localhost:8001/admin/ingest/copernicus-dem/run-now
curl -X POST localhost:8001/admin/ingest/dem-hydrology/run-now
curl -X POST localhost:8001/admin/ingest/sentinel/run-now
curl -X POST localhost:8001/admin/ingest/glof-risk/run-now
curl localhost:8001/aois/shisper_lake/risk
curl localhost:8001/plugins
docker compose exec backend pytest tests/ -v   # unit + integration, 49 tests
```

Viewer: `http://localhost:8080`. API docs: `http://localhost:8001/docs`.
