# Badsawat Lake Platform — Architecture (v1)

Event-driven digital twin / GLOF early-warning backend for Badsawat Lake (also spelled Badswat), Immit Valley, Ishkoman, Ghizer District, Gilgit-Baltistan, Pakistan — the debris-dammed lake formed by the 17 July 2018 GLOF that blocked the Ishkoman River. This document describes the system as actually built and verified against live data, including a few deliberate deviations from the original plan where reality (real APIs, real dependency ecosystems, real terrain) argued for a different choice.

**This is the foundational document, not the whole system.** A second digital twin — the Thakot-Dasu KKH landslide corridor (102 road segments, not a lake) — was built on top of this same event bus/plugin/DB layer and is documented separately in [`docs/landslide_corridor_architecture.md`](landslide_corridor_architecture.md). **As of this writing, the corridor twin is the one with live data in the running database (102 corridor-segment AOIs loaded); Badsawat Lake's AOI config (`config/aois/badsawat_lake.yaml`) exists on disk but has not been `POST /admin/aois/reload`-ed into this deployment, so 0 lake AOIs are currently active.** Read both documents before assuming which system a given API response or cron tick belongs to.

**Note on the AOI switch:** this platform was originally built and empirically validated (§7) against Shisper Lake, Hunza Valley — a different lake in the same UTM zone. It has since been repointed at Badsawat Lake as the area of study. The architecture, event chains, and plugin logic below are AOI-agnostic and unchanged; the terrain-specific empirical numbers in §7 (DEM slope stats, watershed area, water-segmentation lake areas) were measured against Shisper's real data and have **not** yet been re-run against Badsawat's — treat them as illustrative of the method, not as facts about Badsawat, until the pipeline is re-verified against Badsawat's own DEM and Sentinel-2 scenes.

## 1. Scope

v1 is the backend core: event engine, PostGIS schema, ingestion adapters, classical remote-sensing analysis plugins, the GLOF risk engine, a REST/WebSocket API, and a minimal Cesium debug viewer. It is **not** the full digital-twin frontend (layer manager, split-view, simulation UI) described in the original product spec — that's explicitly out of scope for this pass.

Badsawat Lake is the first configured AOI (`config/aois/badsawat_lake.yaml`), not a special case in code. Onboarding a second lake means adding a sibling YAML + boundary GeoJSON and calling `POST /admin/aois/reload`.

## 2. Repository layout

```
badsawat/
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
| `landslide_detection` | stub | **naming trap:** this stub (needs a labeled landslide inventory / trained detector) is *not* where landslide risk scoring lives. Real, working landslide hazard scoring is `landslide_hazard_engine` (15 real weighted factors, corridor segments only) — see `docs/landslide_corridor_architecture.md` §6. This stub was never superseded by it; they're separate, differently-scoped plugins that happen to share a name-adjacent purpose. |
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

**Staleness, not just availability:** `risk_factor_contributions.as_of` records the timestamp of the underlying observation each factor's `raw_value` came from (e.g. a weather reading's `observed_at`, a terrain raster's compute time) — `NULL` for factors that are themselves live rolling-window aggregates (e.g. 30-day-decayed seismic activity) or static reference layers (e.g. fault distance), where a single instant isn't a meaningful concept, not a sign of missing data. `GET /aois/{code}/risk/{id}/breakdown` and `GET /corridors/{code}/hazard` both surface this as `as_of` (ISO timestamp) and a derived `age_hours` per factor, so a risk score built partly on stale InSAR/soil-moisture data (because its source isn't on cron — see §9) is visibly distinguishable from one built on fresh data, instead of both looking equally current. `available=false` and "old `as_of`" are different failure modes and both are now representable.

## 7. Deviations from the original plan (and why)

These are real engineering decisions made when the plan's assumptions didn't survive contact with actual dependency ecosystems or actual terrain data:

- **DEM hydrology: hand-implemented, not richdem/pysheds.** `richdem` has no wheel past Python 3.7 and pins `numpy<2`; `pysheds` pulls in `numba==0.53.1`→`llvmlite==0.36.0`, neither of which builds on Python 3.12. D8 flow direction/accumulation/watershed delineation/stream extraction are well-established textbook algorithms (O'Callaghan & Mark 1984, Horn 1981) — reimplemented directly in numpy/scipy in `plugins/dem_hydrology/core.py`. *Validated against the real Shisper Lake DEM* (mean slope ~49°, watershed area ~0.43 km², both physically plausible for that terrain) *when this was the configured AOI — pending re-run against Badsawat Lake's own GLO-30 tile before its numbers can be trusted.*
- **Lake volume: area-volume power-law scaling, not DEM-margin bathymetry.** `V = 0.104 * A^1.42` (Huggel et al. 2002 / Cook & Quincey 2015) is the real, citable empirical method used in the GLOF literature specifically because bathymetric surveys are rarely available — a better-justified choice than an invented DEM-margin heuristic.
- **Pour-point snapping was necessary, not optional.** The AOI's hand-placed `lake_seed_point` doesn't land exactly on the DEM's extracted drainage cell; `snap_to_stream()` finds the nearest high-accumulation cell within a search radius before delineating the watershed. Without it, the naive pour point produced a watershed of ~740 m² instead of the physically sensible ~0.43 km² *(both figures from the Shisper Lake run — Badsawat's watershed geometry is unmeasured until the pipeline is re-run against it)*.
- **Water segmentation needed a tight window + a threshold floor + a cloud-fraction quality gate**, discovered empirically against real scenes: a valley-wide Otsu threshold merged the lake with the adjacent Hunza river into one connected blob (confirmed: a single polygon with area 10.7M m² and perimeter 219km). The fix was threefold — window the read to a small buffer around the lake seed point (`lake_window_radius_m` in AOI config), floor the Otsu threshold at McFeeters' standard 0.0 cutoff, and reject observations where cloud cover over the lake window exceeds 10% (cloud sitting directly over the lake fragments the polygon into slivers rather than shrinking it cleanly). After these fixes, three cloud-clear real Shisper Lake scenes gave a self-consistent 2.9–4.1 km² lake area over five weeks; two cloudy scenes were correctly rejected rather than corrupting the series. *The same failure mode (lake merging with the adjacent Ishkoman River) is expected at Badsawat and the fix should transfer, but the window/threshold/cloud-gate values have not yet been re-validated against real Badsawat Lake scenes.*
- **Sentinel-2/1 primary source is the free AWS `earth-search` STAC catalog, not Copernicus Data Space Ecosystem.** No credentials needed, so the full ingestion→segmentation→metrics→risk chain runs on real live imagery today. CDSE is coded as a secondary/future source (§9) with a genuine, live-tested catalog search — but registers scenes as `pending_credentials` and does not process them further, since CDSE requires an authenticated download of the whole `.SAFE` product to get at the bands.
- **Docker build is broken on this host** (a nested-container apparmor/runc interaction — confirmed with a trivial `RUN echo` in a throwaway image; every `docker build` RUN step fails identically regardless of what it runs). Backend/worker use the stock `python:3.12-slim`/`nginx:alpine` images directly with dependency installation moved into the container's startup `command:` (via `uv`, not plain `pip`, since plain pip's resolver took several minutes backtracking on `earthaccess`'s dependency chain where `uv` took ~10 seconds). Switch back to `build: ./backend` once the host's Docker build path is fixed — the Dockerfile is kept for that.

## 8. Deployment

`docker compose up -d`: `postgis` (PostGIS 16-3.4), `redis` (7-alpine), `backend` (FastAPI + uvicorn --reload), `worker` (arq, hosts all `cron_jobs` — no separate scheduler container), `viewer` (nginx serving the static Cesium page). Only `backend` (mapped to host port 8001 — 8000 was already in use by an unrelated service on the dev host) and `viewer` (8080) are published.

**Operational gotcha: `restart: unless-stopped` only survives the Docker *engine* restarting, not the Docker *Desktop application* not being open at all.** On this Windows dev host, Docker Desktop does not launch itself on login by default — if it isn't running, `docker ps` fails outright (no engine to ask), and every cron job in `worker` is dormant, silently, with no alert (there's no watchdog above Docker itself). Once Docker Desktop is manually started, all 5 containers resume automatically (confirmed live: they resumed within seconds of the engine coming up, no `docker compose up` needed) — but getting Docker Desktop itself running is a manual step outside this compose file's control. If unattended uptime matters, either enable Docker Desktop's "start on login" setting or move this deployment to a host that runs the daemon directly (e.g. Linux + systemd) instead of the Desktop wrapper.

First-time setup: `alembic upgrade head`, then `POST /admin/aois/reload` to load `badsawat_lake.yaml` into the `aois` table.

## 9. Ingestion sources — and what's actually on autoupdate

**Every ingestion/analysis module is reachable manually via `POST /admin/ingest/{source}/run-now` (see `INGEST_RUNNERS` in `api/routes/admin.py`) regardless of whether it's also scheduled. Only the sources marked "cron" below run unattended; everything else sits on whatever data was last manually triggered until someone (or a future cron addition) reruns it.** This distinction is easy to miss because both paths call the exact same underlying function — there is no behavioral difference between a scheduled tick and a manual trigger, only whether one happens automatically.

| Source | Status | Cron cadence | Notes |
|---|---|---|---|
| Open-Meteo | live | 1h | forecast + archive, no key |
| USGS Earthquake | live | 15min | FDSN query, no key |
| Sentinel STAC (`earth-search`) | live | 6h | free AWS-hosted Sentinel-2/1 COGs — primary satellite source |
| Rainfall analysis (24h/3d/7d windows) | live | 1h, 5 min after Open-Meteo's tick | DB-only recompute off already-ingested weather, no external call |
| ERA5 reanalysis temperature | live | 1d | Copernicus CDS; per-day DB dedup makes a re-run a no-op for already-fetched days |
| SMAP soil moisture (9km) | live | 1d | NASA Earthdata; same per-day dedup |
| InSAR job status polling | live | 6h | checks already-submitted HyP3 jobs to completion; real HyP3 auth only happens when a job is actually pending, so it's a cheap no-op cron tick the rest of the time. **Job *submission* itself stays manual** (`POST /admin/corridors/{code}/insar/submit`) — it consumes paid HyP3 quota, so auto-submitting on a schedule is a deliberate non-goal, not an oversight. |
| Copernicus DEM GLO-30 | live | none (manual) | boundary doesn't change once fetched, so cron would be pure waste |
| Land cover (ESA WorldCover) | live | none (manual) | static per-boundary dataset with no dedup-on-refetch — running this on cron would insert duplicate identical rows forever, not pick up new information; see `ingestion/land_cover.py`'s own docstring |
| SoilGrids, GPM IMERG | live | none (manual) | see `docs/landslide_corridor_architecture.md` §5 for why these aren't cron'd yet — mostly rate-limit/cost caution, not a technical blocker |
| OSM rivers/infrastructure, historical landslides, GEM faults | live | none (manual, corridor-scoped) | reference layers that change rarely; re-run via `POST /admin/corridors/{code}/{rivers,infrastructure,historical-landslides,faults}/reload` |
| Copernicus Data Space Ecosystem | degraded | 1h (cheap no-op) | real catalog search works with no auth (live-verified); download needs `CDSE_CLIENT_ID`/`SECRET`, not currently set — ask the user when actually wiring in the authenticated download + band extraction |
| NASA Earthdata (CMR) | degraded | 1h (cheap no-op) | real CMR granule search works with no auth (live-verified against HLS Landsat + MOD10A1); download needs `EARTHDATA_USERNAME`/`PASSWORD` |

Full cron wiring lives in `backend/app/worker/main.py::WorkerSettings.cron_jobs` — that file is the single source of truth for "what's actually alive right now," not this table (keep both in sync, but if they ever disagree, trust the code).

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
curl localhost:8001/aois/badsawat_lake/risk
curl localhost:8001/plugins
docker compose exec backend pytest tests/ -v   # unit + integration, 49 tests
```

Viewer: `http://localhost:8080`. API docs: `http://localhost:8001/docs`.
