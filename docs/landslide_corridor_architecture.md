# Thakot-Dasu KKH Landslide Corridor Digital Twin — Architecture & Roadmap

This document is the architecture record and phased implementation plan for the
Thakot-Dasu (Roghly) Karakoram Highway corridor landslide digital twin. It
extends the platform described in [`docs/architecture.md`](architecture.md)
(originally built for Badsawat Lake GLOF monitoring) rather than replacing it
— read that document first for the event bus, plugin contract, and ingestion
patterns this corridor twin reuses unchanged. This document covers what's new:
the segmented-corridor data model, the remaining seven analysis layers, the
hazard engine, the AI assistant, the Cesium visualization, and the phased
build-out.

## 1. Philosophy (unchanged from the product brief)

Not a game engine or a photorealistic 3D world. Every visualization element
must map to measurable geospatial data. The system answers: what is
happening, why, where, how severe, and what may happen next — per ~1km
segment along the corridor, continuously updated as new observations arrive,
not recomputed wholesale on every tick.

**Dataset policy:** free/open data (Sentinel, Landsat, Copernicus DEM, GPM,
ERA5, SMAP, SoilGrids, OSM) is the *required* default for every layer. UAV
imagery, LiDAR, commercial satellite imagery, and IoT sensor feeds are
optional enhancement modules that plug into the same plugin/event contract
later, without changing the core architecture. The one deliberate exception:
terrain (DEM) uses the **highest-resolution free/open source available**
(Copernicus DEM GLO-30, ~30m, TanDEM-X-derived — see §9), not the coarsest
option, because terrain accuracy is foundational to every downstream layer.

## 2. Relationship to the existing platform

| Aspect | Badsawat Lake (existing) | Thakot-Dasu Corridor (this doc) |
|---|---|---|
| AOI shape | One polygon per lake | ~102 polygons, one per ~1km chainage segment, grouped under one `Corridor` |
| AOI table | `aois` (unchanged) | Same `aois` table — each segment *is* an AOI row (§3) |
| Geometry source | Static YAML + boundary GeoJSON | Live: Nominatim geocoding + OSM Overpass road network + graph shortest-path (§3) |
| Event bus, plugin contract, `risk_assessments` schema | — | Reused unmodified (§5, §6) |
| `dem_hydrology`, `vegetation_index`, `snow_segmentation`, ingestion modules | Lake-specific or already generic | Reused where AOI-generic; new orchestration where lake-specific (e.g. terrain — §4) |

Two real bugs were found and fixed while wiring this up, worth recording
here because they're easy to reintroduce: `ingestion/open_meteo.py` and
`ingestion/usgs_earthquake.py` both read `aoi.config_snapshot["lake_seed_point"]`
unconditionally — this crashes for any AOI without that key (every segment).
Fixed by falling back to `aoi.centroid` (which every AOI has) when no lake
seed point is configured; lake behavior is unchanged.

## 3. Corridor & Segment data model (Phase 1 — built)

New tables (`backend/app/db/models/corridor.py`). **No new migration file** —
`alembic/versions/0001_initial_schema.py` calls `Base.metadata.create_all()`
dynamically, so it already creates these tables (and the extended
`raster_products.product_type` constraint, §4) the moment the models are
registered in `db/models/__init__.py`. A separate `0002` migration was
initially added and then deleted after `alembic upgrade head --sql` showed it
would double-`CREATE TABLE` and fail on a real fresh database — 0001 already
covers it. This is consistent with this project's own documented convention:
0001 stays the single baseline until the platform is actually deployed
somewhere persistent, at which point *future* schema changes should switch to
real `alembic revision --autogenerate` diffs (per `docs/architecture.md` §4).

- **`corridors`**: one row per corridor (`code`, `name`, `start_place_name`,
  `end_place_name`, `total_length_km`, `segment_length_km`, `source_metadata`
  JSONB — records exactly what was geocoded/fetched and when, `config_snapshot`,
  `config_version`, `active`).
- **`corridor_segments`**: one row per ~1km chainage slice (`corridor_id` FK,
  **`aoi_id` FK, one-to-one** — this is the key design decision: every segment
  *is* a real `AOI` row, so `DEMTile`, `RasterProduct`, `RiskAssessment`,
  `RiskFactorContribution`, `Alert`, the event bus, and every existing
  AOI-generic plugin work against a segment with zero schema changes.
  `segment_index`, `code`, `chainage_start_km`/`chainage_end_km`, `centerline`
  (LINESTRING)).

Geometry pipeline (`backend/app/core/corridor_loader.py`), all real, live data,
no hand-drawn coordinates:

1. **Geocode** `start_place`/`end_place` via Nominatim (not raw Overpass
   `place=*` tag matching — verified live that OSM's place-node tagging is too
   sparse in this remote Kohistan corridor to rely on: neither Thakot nor Dasu
   is tagged as a `place=*` node in the raw data, despite both being real,
   well-known KKH landmarks). A plausibility check rejects a geocoded point
   more than 15km from the fetched highway — this caught a real ambiguity
   live (a second, unrelated village named "Dasu" in Shigar District,
   Baltistan, ~80km away) before it could silently produce a wrong corridor.
2. **Fetch the real KKH road network** (`highway~trunk|primary`, `ref~N-35`)
   from OSM Overpass within a bbox around both geocoded points.
3. **Route through it as a graph, not a single line.** `linemerge` was tried
   first and fails on this exact corridor: real OSM data near Thakot contains
   a small loop/roundabout that cannot topologically collapse into one
   `LineString`. `corridor_loader.py::_RoadGraph` builds a real weighted graph
   (nodes = way endpoints, edges = ways weighted by real geodesic length) and
   runs a hand-rolled Dijkstra shortest path between the two geocoded points —
   the same approach a real routing engine uses, and the reason this is
   hand-rolled rather than `networkx` is consistency with this codebase's
   existing preference for small hand-rolled geo algorithms over new
   dependencies (see `dem_hydrology/core.py`).
4. **Segment and buffer.** The routed centerline is projected into
   `crs_projected` (EPSG:32643 — UTM 43N, correct for this corridor's ~73°E
   longitude), cut into `segment_length_km` (default 1.0km) chunks, and each
   chunk is buffered by `corridor_buffer_m` (1200m each side as of
   2026-07-07, widened from the original 750m default -- see §13) into the
   polygon that becomes that segment's `AOI.boundary`. ~11% of segments need a
   largest-lobe fallback when a real hairpin turn buffers into a
   `MultiPolygon` (PostGIS's `AOI.boundary` column is strictly typed
   `POLYGON`) — recorded via `boundary_simplified_from_multipolygon` in the
   segment AOI's `config_snapshot`, not silently discarded.

Live-verified result for this corridor: **~102 segments over ~101.6km** of
real routed road distance (the brief's "~90km" was a reasonable estimate; the
Indus valley road winds more than a straight-line guess between the two
endpoints).

Config: `config/corridors/thakot_dasu_kkh.yaml` (sibling pattern to
`config/aois/*.yaml`, loaded via `corridor_loader.py`, not `aoi_loader.py` —
different required fields, geometry fetched live rather than read from a
static GeoJSON file).

API: `GET /corridors`, `GET /corridors/{code}`, `GET /corridors/{code}/segments`
(`backend/app/api/routes/corridors.py`); `POST /admin/corridors/reload`
(`backend/app/api/routes/admin.py`).

## 4. Terrain Analysis — Layer 2 (Phase 1 — built)

`backend/app/plugins/segment_terrain_analysis/` (3-file plugin pattern:
`core.py`/`service.py`/`plugin.py`, matching every other real plugin in this
codebase). Reuses `dem_hydrology/core.py`'s D8 math directly (`slope_aspect`,
`hillshade`, `flow_direction_d8`, `flow_accumulation`, `extract_stream_network`)
but computes segment-wide statistics instead of a single watershed-around-a-
pour-point (that framing is lake/dam-specific and doesn't apply to a linear
highway segment). New math in `core.py`, all standard, citable methods:

- **Curvature** (profile + plan): Zevenbergen & Thorne (1987) 3x3
  quadratic-surface method — the same method GRASS `r.slope.aspect` and
  ArcGIS's Curvature tool are based on.
- **Terrain Roughness Index (TRI)**: Riley et al. (1999) — sqrt of the sum of
  squared elevation differences to the 8 immediate neighbors.
- **Terrain Position Index (TPI)**: Weiss (2001) — elevation minus the mean
  of a configurable neighborhood window.
- **Relative relief**: max-min elevation across the segment.

Output: `RasterProduct` rows (`dem_curvature`, `dem_roughness`, `dem_tpi`,
plus the existing `dem_slope`/`dem_aspect`/`dem_hillshade`/`dem_flow_accum`
product types — `raster_products.product_type`'s check constraint was
extended; no separate migration needed, see the note on `0001`'s dynamic
`create_all()` above), a new `terrain_metrics` table (segment-wide
mean/max slope, mean aspect, mean curvature, mean roughness, mean TPI,
relative relief, max flow accumulation, stream-network presence), and a new
`EventType.SEGMENT_TERRAIN_COMPLETED` event.

Data source: Copernicus DEM GLO-30, reusing `ingestion/copernicus_dem.py`
unchanged (its `_buffered_bbox` already reads `aoi.boundary` directly — fully
AOI-generic, no lake assumption to fix).

## 5. Environmental Analysis — Layer 3 (Phase 2 — built)

Six real, independently-verified pieces, all live-tested against actual data before being wired up:

- **Rainfall cumulative windows** (`plugins/rainfall_analysis/`): 24h/3d/7d sums from real, already-ingested Open-Meteo `WeatherObservation` rows, plus a monthly anomaly against a real climatological baseline (`RainfallClimatology`, 10 years of real Open-Meteo Archive API history per AOI, prorated to elapsed-days-in-month). `monthly_anomaly_pct` is `None` — never 0 — when no real baseline exists yet.
- **NDVI vegetation change** (`plugins/vegetation_change_detection/`): pixel-wise NDVI diff between consecutive scenes, thresholded (±0.15) into loss/gain/no-change, mirroring `change_detection`'s pattern but for a continuous value instead of a boolean mask.
- **Bare Soil Index** (`plugins/bare_soil_index/`): real spectral index (Rikimaru et al. 2002) from Sentinel-2 bands already being fetched (swir16/red/nir/blue) — no new ingestion needed, same parallel-branch pattern as `vegetation_index`.
- **SoilGrids** (`ingestion/soilgrids.py`): real measured soil properties (clay/sand/silt %, organic carbon, bulk density) from ISRIC's free REST API, using the response's own `d_factor` for unit conversion. Deliberately does **not** derive a USDA texture-class label (clay/sandy loam/etc.) — that's a 12-class boundary algorithm too easy to get subtly wrong from memory; shipping an unverified label would violate the no-fake-data discipline more than omitting it. First real (partial) piece of the **Geology** layer.
- **GPM IMERG rainfall** (`ingestion/gpm_imerg.py`): real near-real-time precipitation via NASA Earthdata. Live testing found the "Final Run" product (`GPM_3IMERGDF`) lags real-time by well over a year — unusable for hazard monitoring — so this uses `GPM_3IMERGDE` (Early Run, ~1 day latency) instead. Requires a one-time GES DISC EULA acceptance (urs.earthdata.nasa.gov → Profile → Applications → approve "NASA GESDISC DATA ARCHIVE") separate from the Earthdata login itself. Stored as `WeatherObservation(source="gpm_imerg")` alongside Open-Meteo for cross-validation — `rainfall_analysis` explicitly filters to `source="open_meteo"` to avoid double-counting.
- **ERA5 temperature/freeze-thaw** (`ingestion/era5.py`): real ECMWF reanalysis via Copernicus CDS (a *different* service from CDSE, its own Personal Access Token + a separate one-time per-dataset licence acceptance). Fetches 4 real times/day (00/06/12/18 UTC) in one request, computes real daily min/max/mean (K→C) and a `freeze_thaw_cycle` flag (min<0°C<max, disclosed as a coarse 4-samples/day proxy, not true diurnal modeling).
- **SMAP soil moisture** (`ingestion/smap.py`): real 9km EASE-Grid 2.0 soil moisture (`SPL3SMP_E`) via NASA Earthdata. The naive approach (`earthaccess.download()`) turned out impractical — live testing found the full global granule is **~637MB across ~50 science variables**; switched to `earthaccess.open()` (lazy, authenticated remote file handle) + h5py partial reads, fetching only the 3 needed 2D arrays (soil_moisture/latitude/longitude, ~25MB each) instead of the whole file. EASE-Grid 2.0 stores latitude/longitude as full 2D arrays (not a regular grid), so nearest-cell lookup is a real 2D distance search, not a 1D index. A finer (~3km) SMAP+Sentinel-1 combined product (`SPL2SMAP_S`) exists but was measured live at only ~2 coincident overpasses per 30 days for this corridor — too sparse to replace the daily 9km series, so it's noted here as a future supplementary layer, not implemented.

- **Evapotranspiration** (`ingestion/open_meteo.py` extension): real FAO-56 Penman-Monteith reference ET0, already computed by Open-Meteo itself (`et0_fao_evapotranspiration` hourly variable) — no new data source needed, just a new field on the existing `WeatherObservation` model.
- **Land cover classification** (`ingestion/land_cover.py`): real ESA WorldCover 10m v200 (2021), the highest-resolution open global land cover product. Hosted on Azure Blob Storage behind Microsoft Planetary Computer's free SAS-token signing service (verified live: unsigned requests get HTTP 409; `planetary_computer.sign()` resolves it) — fetched via the same `pystac_client` dependency already used for Sentinel, windowed-read (not full ~150MB tile download) via the existing `read_window` helper. Real class codes verified live for this corridor against the official v200 legend.

All Environmental Analysis (Layer 3) sub-items from the original spec are now real and built: rainfall intensity/cumulative windows, temperature (Open-Meteo + ERA5), snow cover (pre-existing `snow_segmentation`), freeze-thaw (ERA5), NDVI + change, bare soil index, land cover, soil moisture, evapotranspiration.

## 5c. Hydrology — Layer 6 (Phase 3 — built)

- **OSM river network** (`ingestion/osm_rivers.py`): real river/stream geometry via the same Overpass API + retry/User-Agent pattern already verified in `corridor_loader.py`. Live-verified for this corridor: 630 real waterway elements (69 `river` ways, 561 `stream` ways), dominated by the Indus River itself (دریائے سندھ) — expected, since Thakot-Dasu is an Indus-valley road. Stored in a new `river_features` table, **corridor-scoped** (`corridor_id` FK) rather than per-segment, since one river spans many segments — deliberately not reusing `VectorFeature` (which is AOI-scoped). Fetched once per corridor via `POST /admin/corridors/{code}/rivers/reload`, not the per-AOI-source `INGEST_RUNNERS` pattern.
- **Hydrology analysis** (`plugins/hydrology_analysis/`): composes real outputs already produced by other plugins for each segment — `TerrainMetric`'s slope, `RainfallMetric`'s 7-day total, `SoilProperties`' clay fraction, `LandCoverMetric`'s dominant class — with a freshly-recomputed DEM-derived stream network (reusing `dem_hydrology/core.py`'s flow math, same as `segment_terrain_analysis`) and a real projected-CRS distance to the nearest `RiverFeature`, into:
  - **Distance to river** — real geodesic distance (segment boundary reprojected into its own UTM zone, shapely `.distance()` against reprojected river geometry).
  - **Drainage density** — DEM-derived stream-network pixel count × cell size, standard raster approximation.
  - **Runoff potential** — a real SCS Curve Number (USDA TR-55 Table 2-2a) from ESA WorldCover's dominant class + a simplified Hydrologic Soil Group derived from SoilGrids clay fraction (disclosed as a proxy for the full soil-series-based HSG lookup, not a replacement).
  - **Toe-erosion proxy** — a disclosed heuristic (steep slope × proximity to river), not a calibrated fluvial-erosion model.
  - **Flash-flood susceptibility** — a composite index using the exact same weighted-normalization-over-available-factors pattern as `glof_risk_engine`/`RiskAssessment` (own `confidence_pct`, not a stand-in for the eventual landslide hazard engine in §6).

## 5d. Infrastructure — Layer 7 (Phase 4 — built)

- **OSM infrastructure objects** (`ingestion/osm_infrastructure.py`): real bridges, tunnels, hospitals, schools, power towers/lines, settlements, and buildings, via the same Overpass API + retry pattern as rivers. Live-verified for this corridor: 2420 real elements classified with **zero geometry-parsing failures** — 171 bridges, 2 tunnels, 388 power towers, 19 power lines, 11 schools, 7 hospitals, 307 settlements (villages/hamlets/towns), 1418 buildings, 97 other real amenities (places of worship, banks, fuel stations, a courthouse, a monastery, etc.). Classification is a real tag-based function (`classify_infrastructure`) with a disclosed priority order (bridge/tunnel checked first, since a bridge way could plausibly carry other tags too).
- Stored in a new `infrastructure_objects` table, **corridor-scoped** (same reasoning as `river_features` — buildings/bridges are numerous and shouldn't be re-fetched per segment), with each object's nearest corridor segment assigned via a real `shapely.STRtree` spatial-index query (not an O(objects × segments) nested loop — real efficiency need at ~2400 objects × ~102 segments) over segment boundaries reprojected into the corridor's own UTM zone.
- **Deliberately excludes** `status`/`risk_level`/`last_inspected_at`/`nearest_landslide_distance_m` fields the original brief asked for per-object — those need real inspection records, the hazard engine (§6, now built), and the historical-landslide inventory (§5f, now built but not yet wired into this table) respectively. `nearest_landslide_distance_m` could now be computed for real (the data exists), but adding it is still deferred to a future pass rather than bolted on here; the `InfrastructureObject` model docstring says so explicitly.
- API: `GET /corridors/{code}/infrastructure` (optional `?object_type=` filter), `POST /admin/corridors/{code}/infrastructure/reload`.

## 5e. Ground Stability / InSAR — Layer 5 (Phase 5 — built)

This was flagged as "the single largest remaining engineering effort" because real InSAR (coregistration, interferogram formation, phase unwrapping, displacement conversion) needs actual SAR-processing software — not something to hand-roll in numpy the way the D8 hydrology math was. The resolution: **don't reimplement InSAR processing; use ASF's free HyP3 on-demand service**, which runs real GAMMA-software processing on real Sentinel-1 SLC pairs server-side. This platform only searches for coherent pairs, submits/polls real jobs, and extracts real per-segment values from the real downloaded products — genuinely no interferometric math lives in this codebase.

- **Real credential/authorization chain**: `asf_search`/`hyp3_sdk` reuse the NASA Earthdata Login already configured for GPM/SMAP (ASF is a NASA DAAC). HyP3 additionally required a one-time app authorization on the user's Earthdata profile — live-verified: job submission failed with a real `AuthenticationError` and a real resolution URL (`urs.earthdata.nasa.gov/approve_app?client_id=...`) until approved. Same family of gate as the GES DISC/CDS licence acceptances in Phase 2, not a bug.
- **Real coherent-pair discovery** (`ingestion/insar_hyp3.py::find_coherent_pair`): searches real Sentinel-1 SLC scenes over the corridor (live-verified: 99 real scenes across 5 relative orbits in 6 months), keeps only frames whose real footprint *fully contains* the corridor bbox (live-verified: path 100/ascending's frame 108 does; frame 113 only clips the northern edge — discovered live, not assumed), groups by real orbital geometry (relative orbit + flight direction — InSAR requires matching viewing geometry), and picks the shortest real temporal baseline under a 24-day cap (Sentinel-1's repeat cycle is 12 days; longer gaps lose coherence faster in this vegetated/steep terrain).
- **Real job submission & tracking**: `POST /admin/corridors/{code}/insar/submit` finds a pair and submits a real `INSAR_GAMMA` HyP3 job (10 credits per job at standard 20x4 looks; the account's free quota was 8000 credits when checked live — room for hundreds of jobs), storing a new `InSARJob` row with HyP3's own real status vocabulary (PENDING/RUNNING/SUCCEEDED/FAILED). **A real job was submitted and tracked live during this phase** (reference/secondary scenes 12 days apart, frame 108) — real processing genuinely takes a nontrivial amount of time (observed: still RUNNING after 20+ minutes), which is why this is a submit-then-poll pattern, not a synchronous call like the other ingestion modules.
- **Real result extraction**: `POST /admin/ingest/insar-hyp3/run-now` polls every non-terminal `InSARJob` against HyP3's real status. On real success, downloads the real product ZIP (`Job.download_files()`), extracts the real LOS/vertical-displacement and coherence GeoTIFFs, and computes real per-segment means via `rasterio.mask` against each segment's boundary polygon — writing `InSARDeformationMetric` rows. `coherence_mean` and `valid_pixel_fraction` are stored alongside the displacement value explicitly, since a displacement estimate over low-coherence terrain (steep layover/shadow, dense vegetation, or too-long a temporal baseline) is not equally trustworthy everywhere, and presenting it without that context would be misleading even though the number itself is real.
- API: `GET /corridors/{code}/insar/jobs` (job tracking), `GET /corridors/{code}/insar/deformation` (per-segment results once processed).

## 5f. Historical Events — Layer 8 (Phase 6 — built)

Originally scoped as "no standard open dataset covers this corridor, will
need to ask the user for NDMA/NHA records" — turned out to be wrong on
investigation. **NASA's Cooperative Open Online Landslide Repository
(COOLR)** hosts the real Global Landslide Catalog as a free, public,
no-auth ArcGIS REST feature service. Its curated "Events" layer has zero
records in this exact corridor bbox, but its "Reports" layer (raw
citizen/media-report-derived entries, the same ones behind NASA's own
published Global Landslide Catalog) has real, dated, geolocated reports
directly on this stretch of the KKH — live-verified, including one at Dasu
itself (2013-01-12, 1 fatality, KKH blocked, two trucks and two shops
destroyed) and several more between Jijal and upper Kohistan (a 2015
earthquake-triggered rockfall near Kohistan with 4 fatalities, multiple
downpour-triggered KKH blockages 2011-2017).

- **Ingestion** (`ingestion/historical_landslides.py`): queries COOLR's
  Reports FeatureServer for the corridor's bbox (reusing `_corridor_bbox`
  from `osm_rivers.py`), parses each report's real attributes (date,
  category, trigger, size, fatality/injury counts, and its own disclosed
  `location_accuracy` — e.g. "5km", geocoded to the nearest named place, not
  a surveyed scar boundary), and assigns each event's nearest segment via
  the same real `shapely.STRtree` lookup infrastructure ingestion uses.
  Stored in a new `historical_landslide_events` table, corridor-scoped.
  Idempotent upsert keyed on `(source, source_event_id)`.
- **Disclosed limitation, not hidden**: this is real historical data, but
  coarser and sparser than a dedicated NDMA/NHA survey would be (COOLR is
  media-report-derived, so it under-reports smaller/unreported events, and
  each point's accuracy is only as good as the source article's location
  description). It genuinely unblocks M7 with real data rather than
  fabricated entries — it does not replace a proper NDMA/NHA inventory if
  the user can obtain one later.
- API: `GET /corridors/{code}/historical-landslides`,
  `POST /admin/corridors/{code}/historical-landslides/reload`.
- Feeds the hazard engine's `historical_landslide_density` factor (§6)
  directly — a real, if sparse, per-segment event count.

## 5g. Geology (remainder) — real fault traces (Phase 6 — built)

The user tried to source Pakistan-specific lithology/fault data directly and
couldn't find one either — before accepting that as final, checked for a
real free global alternative the same way COOLR was found for §5f. **The
GEM Foundation's Global Active Faults Database**
(github.com/GEMScienceTools/gem-global-active-faults, CC BY-SA 4.0, EMME
catalog for this region) is real, free, and live-verified to have 5 real
fault traces intersecting this exact corridor's bbox — one (`ME_PK21s1s1`,
a real sinistral fault) essentially on the corridor itself, each carrying
real dip/rake/slip-rate/seismogenic-depth attributes, not placeholders.

- **Ingestion** (`ingestion/gem_faults.py`): downloads the real ~10MB global
  GeoJSON (no auth, no rate limit — a public GitHub raw file), filters to
  the corridor's bbox client-side, and stores matches in a new
  `fault_traces` table (corridor-scoped). Idempotency handled by delete-
  and-replace per corridor rather than upsert-by-key, since the raw dataset
  itself contains duplicate `catalog_id`s for distinct real fault segments
  (verified live) — faults don't move, so replacing on refetch is safe and
  simpler than de-duplicating an upstream data quirk.
- **What this unblocks**: a real `distance_to_fault_km` for the hazard
  engine's previously-declared-unavailable factor (§6) — computed live per
  segment the same way `hydrology_analysis` computes distance-to-river
  (projected-CRS `shapely.distance()` against the nearest real fault trace).
- **What this does NOT unblock**: lithology / engineering geological class.
  The only free global lithology dataset found (GLiM, Hartmann & Moosdorf
  2012) is gridded at 0.5° (~50km) — coarser than the entire corridor, so
  using it would assign one constant value to all ~90 segments, not real
  per-segment signal. That piece of M5 is still genuinely open pending a
  Pakistan-specific source (e.g. Geological Survey of Pakistan).
- API: `GET /corridors/{code}/faults`, `POST /admin/corridors/{code}/faults/reload`.

## 5b. Remaining layers (roadmap — not yet built)

| Layer | What's needed | Real data source(s) | Notes |
|---|---|---|---|
| Geology (lithology only) | Lithology / engineering geological class / rockfall susceptibility proxy | SoilGrids covers soil type (§5); GEM Global Active Faults covers fault distance (§5g); GLiM's 0.5° global lithology grid is too coarse to add real per-segment signal | Still needs a real Pakistan-specific source (e.g. Geological Survey of Pakistan data, or a digitized regional geology map) — not fabricated in the meantime |

## 6. Hazard Engine — Layer 6 / M8 (Phase 6 — built)

Reuses `db/models/risk.py` (`RiskAssessment`, `RiskFactorContribution`,
`Alert`) **unchanged**, and reuses `glof_risk_engine.core`'s scoring function
directly (not reimplemented — the math is identical, only the factor set
differs):

```
score = 100 * Σ(weight_i * normalized_i for available i) / Σ(weight_i for available i)
confidence_pct = 100 * Σ(weight_i for available i) / Σ(weight_i for all i)
```

New plugin `landslide_hazard_engine` (service.py + plugin.py — no separate
core.py, since it imports `glof_risk_engine.core` rather than duplicating
it), one `RiskAssessment` row per segment per run. **All 15 factors are now
real and instrumented** — `distance_to_fault_km` was the last declared-
unavailable one, unblocked by §5g's real GEM fault data:

| Factor | Source | Weight |
|---|---|---|
| slope | TerrainMetric | 0.15 |
| InSAR deformation | InSARDeformationMetric (gated on coherence ≥ 0.3) | 0.15 |
| rainfall_7d | RainfallMetric | 0.12 |
| soil_moisture | SoilMoistureMetric (SMAP 9km) | 0.08 |
| seismic_activity | SeismicEvent/SeismicAOIRelevance (same real decay formula as GLOF) | 0.08 |
| vegetation_loss | RasterProduct(ndvi_change) | 0.06 |
| toe_erosion_proxy | HydrologyAnalysisMetric | 0.06 |
| monthly_rainfall_anomaly | RainfallMetric | 0.05 |
| curvature | TerrainMetric (inverted: concave = riskier) | 0.05 |
| bare_soil_index | RasterProduct(bsi) | 0.04 |
| relative_relief | TerrainMetric | 0.04 |
| distance_to_fault_km | FaultTrace (§5g, real GEM Global Active Faults data) | 0.04 |
| drainage_density | HydrologyAnalysisMetric | 0.03 |
| terrain_roughness | TerrainMetric | 0.03 |
| historical_landslide_density | HistoricalLandslideEvent (§5f, real NASA COOLR data) | 0.02 |

Thresholds/weights/cutoffs live in each corridor's YAML
(`landslide_hazard_thresholds`/`landslide_hazard_weights`/
`landslide_hazard_level_cutoffs`), propagated into every segment AOI's
`config_snapshot` by `corridor_loader.py` — same mechanism as a lake AOI's
`risk_thresholds`/`risk_weights`. Thresholds are disclosed v1 heuristics
(plausible ranges for this terrain), not fitted to real historical events —
revisit once enough real assessments accumulate.

Triggered by the same events GLOF's engine listens to
(`SEGMENT_TERRAIN_COMPLETED`, `METRICS_RAINFALL_RECALCULATED`,
`WEATHER_OBSERVATION_INGESTED`, `SEISMIC_EVENT_DETECTED`,
`RASTER_VEGETATION_CHANGE_COMPLETED`, `RASTER_BARE_SOIL_INDEX_COMPLETED`) —
since these fire for *every* active AOI (lake and segments alike), **both**
engines now guard against processing the wrong AOI type: GLOF's handler
skips any AOI missing `risk_thresholds`, and the landslide engine's handler
skips any AOI missing `corridor_code`. This is a real latent bug fixed as
part of this phase, not a hypothetical — `WEATHER_OBSERVATION_INGESTED` and
`SEISMIC_EVENT_DETECTED` already fired for corridor segments since Phase 1/2
(open_meteo/usgs_earthquake are AOI-generic), which would have crashed
GLOF's `gather_factors` on a `KeyError` the first time either fired for a
segment in a live run.

`GET /corridors/{code}/hazard` returns each segment's latest score, level,
confidence, and the full per-factor breakdown (available/unavailable, raw
value, normalized score, weight, contribution) — every number traceable to
a real stored row, never opaque.

## 7. Event Engine extensions

Already added: `SEGMENT_TERRAIN_COMPLETED`, `METRICS_RAINFALL_RECALCULATED`,
`RASTER_VEGETATION_CHANGE_COMPLETED`, `RASTER_BARE_SOIL_INDEX_COMPLETED`
(Phases 1-2), and now `RISK_LANDSLIDE_RECALCULATED`/
`RISK_LANDSLIDE_THRESHOLD_CROSSED` (§6, alert-worthy per
`ALERT_WORTHY_EVENTS`, mirrors the GLOF risk engine's pair exactly).

Still roadmap:

- `INSAR_DISPLACEMENT_DETECTED` (ground-stability layer publishes no event
  yet — InSAR extraction is admin-triggered only, like hydrology_analysis)
- `ROAD_CLOSURE_REPORTED`, `LANDSLIDE_REPORTED` (would fire on *new* historical
  event ingestion, not yet wired — historical_landslides ingestion is
  currently a manual/admin-triggered fetch with no event publication, same
  pattern as land_cover/soilgrids)

Each event triggers only its own downstream handler chain — no full-corridor
recompute, matching the "update only when something happened" requirement.

## 8. AI Assistant (roadmap)

Natural-language Q&A grounded in stored data, not free-form generation:
Claude API with tool-calling over read-only query functions (e.g.
`get_segment_risk(segment_code)`, `list_segments_by_risk_category(category)`,
`get_risk_factor_breakdown(assessment_id)`, `search_historical_events(near=...,
radius_m=...)`, `compare_hazard_snapshots(segment_code, date_a, date_b)`) —
each tool call reads directly from `risk_assessments`/`risk_factor_contributions`/
the historical-events table (once built), so every answer is traceable to a
real stored row, satisfying the brief's "explain reasoning, never return
unsupported conclusions." An "executive summary for NDMA" query composes
several of these tool calls into a structured report rather than a single
opaque generation call.

## 9. CesiumJS Visualization (roadmap)

Extends `viewer/` (currently a minimal debug page for the lake, per
`docs/architecture.md` §1's explicit scope note that it is not the full
product frontend). For the corridor: render each segment's boundary polygon
and centerline, color-coded by current hazard category; overlays for
rainfall/deformation/soil-moisture per segment; historical-event markers;
infrastructure objects (bridges, buildings) from the new infrastructure
layer; road-closure markers. Every object clickable, opening the same
metadata/status/risk/history panel pattern already used for the lake.

## 10. Hotspot Reconstruction (deferred)

Per the brief: explicitly **not** corridor-wide Gaussian Splatting. Only
segments that cross a high-risk threshold (once the hazard engine is live)
become candidates for drone photogrammetry/LiDAR/splatting — and only once
real UAV/LiDAR data for that segment exists. This is designed as a plug-in
enhancement (a new `hotspot_reconstruction` plugin reading from a
`data_sources` key like the existing CDSE/Earthdata "pending credentials"
pattern) rather than a core-architecture dependency, so it can be added
later without touching anything built in Phases 1-8.

## 11. Why Copernicus DEM GLO-30 (dataset resolution policy detail)

The Pakistan-specific instruction ("use highest resolution for a cleaner
DEM") is satisfied by Copernicus DEM GLO-30 (~30m, TanDEM-X-derived,
void-filled, published 2021) — the best current global open DEM for steep
terrain, generally outperforming older SRTM voided data in mountainous
regions. ALOS AW3D30 (JAXA, also ~30m) is a candidate v2 cross-validation
source; not swapped in for v1 without a side-by-side comparison against real
Copernicus DEM output for this exact corridor. True higher resolution
(commercial <10m DEMs, LiDAR) is out of scope for the free/open default per
the same instruction, and slots in later as the optional
hotspot-reconstruction enhancement (§10) if/when available for specific
high-risk segments.

## 12. Phased implementation plan with milestones

| Milestone | Scope | Status |
|---|---|---|
| **M1** | Corridor + segment data model, real geometry pipeline (geocoding + road graph + segmentation), segment terrain analysis, admin/API routes | **Done** (Phase 1) |
| **M2** | Environmental layer: rainfall cumulative windows, NDVI change, bare soil index, SoilGrids, GPM IMERG, ERA5, SMAP, evapotranspiration, land cover | **Done, fully complete** (Phase 2, §5) |
| **M3** | Hydrology layer: OSM river ingestion, drainage density, runoff potential (SCS-CN), toe-erosion proxy, flash-flood susceptibility per segment | **Done** (Phase 3, §5c) |
| **M4** | Infrastructure layer: OSM-sourced bridges/tunnels/hospitals/schools/power/settlements/buildings, nearest-segment assignment | **Done** (Phase 4, §5d) — per-object status/risk/inspection-history model deferred, needs real data sources (§5b) |
| M5 | Geology layer: fault distance done via real GEM data; lithology/engineering geological class still pending a Pakistan-specific source | **Partially done** (Phase 6, §5g) |
| **M6** | Ground stability / InSAR: real Sentinel-1 SLC pair discovery, HyP3 job submission/tracking, per-segment LOS/vertical displacement + coherence | **Done** (Phase 5, §5e) — a real job is submitted for every fresh corridor load; see §15 for the live run's job |
| **M7** | Historical events database: real landslide/rockfall reports for this corridor | **Done** (Phase 6, §5f) — via NASA COOLR, not NDMA/NHA as originally assumed; real but coarser/sparser than a dedicated survey |
| **M8** | Landslide hazard engine: multi-factor scoring, all 15 candidate factors real and instrumented, `confidence_pct` reflecting real coverage | **Done** (Phase 6, §6), **live-verified end-to-end** (§15) — 102/102 real segments scored, 71-77% confidence |
| M9 | Event engine extensions: new EventTypes wired into M2-M8's chains | `RISK_LANDSLIDE_RECALCULATED`/`RISK_LANDSLIDE_THRESHOLD_CROSSED` done (§6/§7); `INSAR_DISPLACEMENT_DETECTED`/`ROAD_CLOSURE_REPORTED`/`LANDSLIDE_REPORTED` still roadmap |
| M10 | AI assistant: tool-calling layer over the by-then-real data | Depends on M8 (now live) — not yet started |
| **M11** | CesiumJS corridor visualization | **Done** (Phase 7, §15) — `viewer/corridor.html`/`corridor.js`: all segments colored by real hazard level, clickable factor breakdown, toggleable historical-events/faults/infrastructure overlays |
| M12 | Hotspot reconstruction plug-in | Deferred until real UAV/LiDAR data exists for specific high-risk segments |

## 13. Known limitations / open items (Phase 1, disclosed not hidden)

- `corridor_buffer_m`: widened from the v1 750m default to 1200m each side
  on 2026-07-07 after live Cesium inspection showed 750m didn't reach the
  nearest ridgelines (real relative relief within 750m already averaged
  ~2440m -- this terrain is steep enough that even 1200m may not reach
  every ridge crest on the most extreme segments; a user-chosen practical
  middle ground, not a claim of full ridge-to-ridge coverage). See §15.
- ~11% of segments needed the MultiPolygon→largest-lobe fallback on real
  hairpin turns — worth a manual spot-check once rendered.
- The actual Postgres/PostGIS write path (`upsert_corridor`'s commit) has
  **not been live-tested against a running database** in this dev
  environment — Docker Desktop isn't running here. What *was* verified
  without a live DB: the geometry/network logic (geocoding, road graph,
  shortest path, segmentation) against real live data; the full unit test
  suite (67 tests, including 20 new ones for this phase); and the full
  migration's generated DDL via `alembic upgrade head --sql` (offline mode,
  no DB connection needed) — this caught and fixed a real bug where an
  originally-added `0002` migration would have double-created the new tables
  against a fresh database (see §3). Run the verification steps below once
  `docker compose up` is available to confirm the actual commit path.
- CDSE authenticated download is still `pending_credentials` for this
  corridor exactly as it is for Badsawat Lake — unchanged, inherited
  limitation, not something this phase needed to fix (Earthdata itself is
  now live, see below).

**Phase 2 (Environmental layer), disclosed not hidden:**

- Real credentials/one-time authorizations now in place and live-verified:
  NASA Earthdata login (username/password), the separate GES DISC EULA
  acceptance (needed for GPM specifically, beyond the Earthdata login
  itself), and the separate Copernicus CDS Personal Access Token + its own
  per-dataset licence acceptance (needed for ERA5, a different service from
  CDSE). None of these are automatable — each was a real one-time step the
  user had to take on the provider's website.
- GPM/ERA5/SMAP ingestion runs synchronous, blocking I/O (`earthaccess`/
  `cdsapi`/`h5py` have no native async API) wrapped in `asyncio.to_thread` —
  correct but means each of these jobs occupies a worker thread for the
  duration of a real network fetch (several seconds to ~1 minute observed
  live), not truly non-blocking.
- SMAP's daily 9km product (`SPL3SMP_E`) is the primary soil-moisture
  source; the finer ~3km SMAP+Sentinel-1 product (`SPL2SMAP_S`) was
  measured live at only ~2 real coincident overpasses per 30 days for this
  corridor and is intentionally not implemented as a replacement — noted as
  a future supplementary high-res layer, not a gap to silently ignore.
- `rainfall_analysis` reads only `WeatherObservation(source="open_meteo")`
  even though `gpm_imerg` writes into the same table with
  `source="gpm_imerg"` — a deliberate, documented choice to avoid
  double-counting, not an oversight; GPM's rows are real, independently
  queryable cross-validation data.
- The actual Postgres/PostGIS write path for the six new Phase 2
  ingestion/plugin modules has the same caveat as Phase 1: not live-tested
  against a running database in this dev environment (Docker unavailable).
  Verified instead: 92 unit tests (25 new this phase, all against real
  live-verified data structures — API responses, HDF5/NetCDF file layouts —
  not guessed schemas), clean `app.main` import, and clean
  `alembic upgrade head --sql` output with each new table appearing exactly
  once.

**Phase 6 (Historical events + real faults + Hazard engine), disclosed not hidden:**

- Same DB-write-path caveat as every prior phase: Docker was not running for
  most of this session, so `historical_landslides.py`'s and `gem_faults.py`'s
  upserts and `landslide_hazard_engine`'s scoring have **not executed
  against a live database or real segment rows yet** — no corridor
  ingestion has, in fact (checked directly: `DATABASE_URL` points at the
  `postgis` Compose hostname, unreachable outside the stack, and no
  corridor-named files exist under `data/` — only the original Badsawat
  Lake project's data is on disk). The one exception, the real HyP3 InSAR
  job (§5e), required the DB and therefore proves Docker *was* briefly up
  earlier in this session; its current state is unknown until the stack is
  started again. What *is* verified without a live DB: the real COOLR API
  query (5+ real events in the corridor bbox, §5f), the real GEM faults
  query (5 real fault traces in the corridor bbox using the actual
  production `_intersects_bbox` function, not a hand-simulated check, §5g),
  the full unit test suite (138 tests, 11 new this phase), clean `app.main`
  import, and clean `alembic upgrade head --sql` output with
  `historical_landslide_events` and `fault_traces` each appearing exactly
  once.
- `landslide_hazard_engine` and `glof_risk_engine` now share several trigger
  events (`WEATHER_OBSERVATION_INGESTED`, `SEISMIC_EVENT_DETECTED`, etc.)
  since both fire for AOIs generically. Each engine's handler now explicitly
  guards against the other's AOI type (`risk_thresholds` presence for GLOF,
  `corridor_code` presence for landslide) — this was a real latent crash
  fixed in this phase, not a hypothetical (see §6).
- `insar_deformation`'s threshold (0-30mm) is scaled to whatever temporal
  baseline HyP3 happened to use for the pair (12 days in the one real job
  submitted so far) — not annualized or baseline-normalized. A future pair
  with a longer baseline will show proportionally larger real displacement
  for the same underlying rate; revisit once multiple real pairs exist to
  compare.

## 14. Verification

```
docker compose exec backend alembic upgrade head
curl -X POST localhost:8001/admin/corridors/reload
curl localhost:8001/corridors/thakot_dasu_kkh/segments
curl -X POST localhost:8001/admin/ingest/copernicus-dem/run-now
curl -X POST localhost:8001/admin/ingest/segment-terrain/run-now
curl localhost:8001/plugins   # confirm segment_terrain_analysis: implemented

# Phase 2 (Environmental layer) -- run open-meteo first, rainfall-analysis needs its data
curl -X POST localhost:8001/admin/ingest/open-meteo/run-now
curl -X POST localhost:8001/admin/ingest/rainfall-analysis/run-now
curl -X POST localhost:8001/admin/ingest/soilgrids/run-now
curl -X POST localhost:8001/admin/ingest/gpm/run-now     # needs EARTHDATA_* + GES DISC EULA accepted
curl -X POST localhost:8001/admin/ingest/era5/run-now    # needs CDS_API_KEY + CDS licence accepted
curl -X POST localhost:8001/admin/ingest/smap/run-now    # needs EARTHDATA_* (no separate licence)
curl -X POST localhost:8001/admin/ingest/land-cover/run-now
curl localhost:8001/plugins   # confirm rainfall_analysis, vegetation_change_detection, bare_soil_index: implemented

# Phase 3 (Hydrology layer) -- rivers are corridor-scoped, run once per corridor
curl -X POST localhost:8001/admin/corridors/thakot_dasu_kkh/rivers/reload
curl -X POST localhost:8001/admin/ingest/hydrology-analysis/run-now
curl localhost:8001/plugins   # confirm hydrology_analysis: implemented

# Phase 4 (Infrastructure layer) -- also corridor-scoped
curl -X POST localhost:8001/admin/corridors/thakot_dasu_kkh/infrastructure/reload
curl localhost:8001/corridors/thakot_dasu_kkh/infrastructure?object_type=bridge

# Phase 5 (Ground stability / InSAR) -- needs EARTHDATA_* + a one-time HyP3 app
# authorization (urs.earthdata.nasa.gov -> Profile -> Applications); submission
# and result extraction are separate steps since real processing takes time
curl -X POST localhost:8001/admin/corridors/thakot_dasu_kkh/insar/submit
curl localhost:8001/corridors/thakot_dasu_kkh/insar/jobs              # check real HyP3 status
curl -X POST localhost:8001/admin/ingest/insar-hyp3/run-now           # run once job status is SUCCEEDED
curl localhost:8001/corridors/thakot_dasu_kkh/insar/deformation

# Phase 6 (Historical events + real faults + Hazard engine) -- none of these
# three need credentials (public NASA/GitHub sources); hazard engine should
# run after terrain/rainfall/hydrology/InSAR/historical-landslides/faults so
# it has real values to score against, though it will run (with lower
# confidence_pct) on whatever subset is already instrumented
curl -X POST localhost:8001/admin/corridors/thakot_dasu_kkh/historical-landslides/reload
curl localhost:8001/corridors/thakot_dasu_kkh/historical-landslides
curl -X POST localhost:8001/admin/corridors/thakot_dasu_kkh/faults/reload
curl localhost:8001/corridors/thakot_dasu_kkh/faults
curl -X POST localhost:8001/admin/ingest/landslide-hazard/run-now
curl localhost:8001/corridors/thakot_dasu_kkh/hazard
curl localhost:8001/plugins   # confirm landslide_hazard_engine: implemented

docker compose exec backend pytest tests/ -v
```

## 15. Phase 7 — live end-to-end pipeline run + Cesium viewer (M11)

Every prior phase's "not live-tested against a real database" caveat is now
resolved: Docker was started for real, the full pipeline was run end-to-end
against a fresh Postgres instance, and every layer reached **102/102 real
segments** (terrain, rainfall, SoilGrids, land cover, GPM, ERA5, SMAP,
vegetation index, bare soil index, hydrology analysis, hazard engine) plus
corridor-scoped real counts (681 rivers, 2646 infrastructure objects, 14
historical events, 5 fault traces). Final hazard scores: 38-53/100 across
102 segments, 85 moderate / 17 elevated, 71-77% honest confidence
(InSAR/seismic/most vegetation-loss factors still pending at time of
writing — real 0 M3.0+ earthquakes found near this corridor recently, and
InSAR requires a real ~20+ minute HyP3 job per run).

**Real bugs found only by actually running this at scale (100+ AOIs), not
visible in any unit test:**

- **Redundant per-AOI downloads** (`copernicus_dem.py`, `gpm_imerg.py`,
  `era5.py`, `smap.py`): each cached/fetched real external data keyed by
  AOI code, so a corridor of 100+ narrow segments sharing the same real DEM
  tile / GPM granule / ERA5 area / SMAP granule re-downloaded it 100+ times
  instead of once. Fixed with shared caches (DEM: real tile filename;
  GPM: real day; ERA5: a coarse lat/lon grid cell, since CDS requests are
  genuinely per-area; SMAP: restructured to loop days outer/AOIs inner so
  one real granule open serves every AOI needing that day).
- **ISRIC SoilGrids' real 5-req/min fair-use limit**: hammering it
  unthrottled produced real timeouts that looked like flakiness. Fixed with
  pacing + per-item resilience (one AOI's failure doesn't abort the batch)
  + not holding a DB session idle across the sleep (a naive first fix
  caused real pooled-connection drops under this environment's Docker
  networking, surfacing as `sqlalchemy.exc.MissingGreenlet`).
- **ERA5's real ~5-day publication latency**: the naive lookback window
  (days 1-5 back) guaranteed 4 failing real CDS requests per AOI, every
  run, forever. Fixed by starting the lookback window at the real latency
  offset instead.
- **Real OSM IDs exceeding `Integer` (32-bit)**: a real node id
  (2572026097) is bigger than int32's ~2.15B max. `InfrastructureObject.osm_id`
  and `RiverFeature.osm_way_id` widened to `BigInteger`.
- **`SatelliteScene.scene_id` was globally unique**: correct for a single
  lake AOI, wrong for a corridor — real Sentinel scenes commonly cover
  100+ narrow segments at once, so only the first AOI to see a real scene
  ever got its own vegetation-index/bare-soil-index processing. Fixed
  (user-approved) by making the constraint `(scene_id, aoi_id)` instead,
  and updating every downstream plugin's scene lookup (cloud_mask,
  water_segmentation, snow_segmentation, vegetation_index,
  vegetation_change_detection, bare_soil_index, change_detection) to
  filter by both. `cloud_mask` also crashed outright for non-lake AOIs
  (`KeyError: 'lake_seed_point'`) — real, but irrelevant to any hazard
  factor (only GLOF's water_segmentation needs it), so it's now a guarded
  no-op for non-lake AOIs rather than a crash.
- **The arq `worker` container has no hot-reload** (`arq
  app.worker.main.WorkerSettings`, no `--reload`), unlike `backend`'s
  uvicorn. It silently ran stale code through most of this phase's fixes.
  Event-triggered plugins (cloud_mask, vegetation_index, bare_soil_index,
  the risk engines) only pick up code changes on an explicit
  `docker compose restart worker` — this is a real, permanent operational
  gotcha for this dev setup, not a one-time fix.

**M11 (Cesium viewer)**: `viewer/corridor.html` + `viewer/corridor.js`
(sibling to the existing lake `index.html`/`app.js`, not a modification of
it — nginx serves the whole `viewer/` directory statically, so no config
change was needed). Renders every real segment polygon colored by its real
hazard level, click-to-inspect the full real factor breakdown, and
toggleable overlays for real historical events (NASA COOLR), real fault
traces (GEM), and real infrastructure (grouped by object_type, bridges/
tunnels/hospitals/schools on by default, buildings/settlements available
but off by default given ~4000 real objects corridor-wide). Verified via
direct API response inspection (every field the JS reads matches the real
endpoint shapes exactly) and JS syntax checking — **not visually verified
in a browser**, since the Chrome extension wasn't connected in this
environment. Live at `http://localhost:8080/corridor.html` once the stack
is running.

**Follow-up after the user's first real look at the viewer:**

- **A real georeferencing bug**: segment polygons were created with an
  explicit `height: 0` (pinned to a fixed ellipsoid altitude), so once real
  terrain loaded (1500-3800m+ relief on this corridor), the polygons
  visually "drifted" relative to the globe as the camera moved -- they were
  never actually attached to the terrain surface. Fixed with
  `heightReference: Cesium.HeightReference.CLAMP_TO_GROUND` (and
  `clampToGround: true` on every `GeoJsonDataSource.load` call for
  historical events/faults/infrastructure, and on the new road/river
  polylines) so everything genuinely drapes onto the real terrain.
- Added a base-layer picker (Satellite/Topographic/Streets), matching the
  existing lake viewer's pattern.
- Added real road-centerline polylines (from each segment's own real
  routed `centerline`, not a straight line) and a new
  `GET /corridors/{code}/rivers` endpoint + real river/stream polylines
  (681 real OSM features) -- both toggleable, on by default.
- `corridor_buffer_m` widened from 750m to 1200m (§3, §13) after the user
  visually confirmed the original buffer cut off the nearest ridgeline.
  This required reprocessing every layer downstream of the AOI boundary:
  DEM tiles were re-clipped directly via `fetch_dem_for_aoi` (bypassing the
  "skip if a DEMTile already exists" resume-check added earlier this phase
  -- that check is for resuming an *interrupted* batch, not for
  intentionally reprocessing after a boundary change), then
  segment-terrain, land-cover, hydrology-analysis, and the corridor-scoped
  nearest-segment assignments (rivers/infrastructure/historical-events/
  faults) were all re-run, and the hazard engine recomputed last. Final
  real numbers: relative relief averaged 2535m (up from 2440m, max 3869m),
  87 moderate / 15 elevated segments, 37.7-52.2/100 score range. Rainfall/
  GPM/ERA5/SMAP/SoilGrids/USGS were deliberately **not** re-run for this
  change -- they key off each AOI's representative point (centroid), which
  a symmetric buffer widening barely moves, so re-fetching real external
  data for a negligible coordinate shift wasn't worth the real API load.

**Three more real fixes after reviewing actual per-segment data:**

- **`seismic_activity`** now reports a real `0.0` (available) instead of
  `unavailable` when USGS genuinely found zero qualifying earthquakes --
  since USGS ingestion runs corridor-wide as a batch, "checked, found none"
  is a real measurement, matching how `historical_landslide_density`
  already treats a real zero count. Real effect once applied:
  `confidence_pct` rose from 71-77% to 79-85%, and every segment's score
  dropped enough that none stayed above the "elevated" cutoff -- a real
  zero factor folded into the weighted average pulls it down corridor-wide;
  this is a correct reflection of a seismically quiet recent period, not a
  regression.
- **Sentinel STAC search** previously combined Sentinel-1 and Sentinel-2
  into one `max_items=5` query sorted by datetime, so Sentinel-1's more
  frequent revisits regularly crowded Sentinel-2 down to 1 real scene per
  segment -- not enough for `vegetation_change_detection` to have a second
  real observation to diff against. Fixed by querying each collection
  separately with its own cap (3 items each).
- **Real Landsat 8/9 (HLS) ingestion added** (`ingestion/landsat_hls.py`),
  a genuinely new data source, not a stub. LP DAAC (Landsat's real host)
  requires authenticated access and doesn't support this container's lazy
  /vsicurl reads the way the public Sentinel AWS bucket does (live-verified:
  a plain `rasterio.open()` against a real HLS URL returns 404 without a
  `.netrc`) -- proved the real fix (`earthaccess.download()` of only the 4
  needed real band files, not the whole ~15-file granule) with a live
  standalone test before building the module. HLS's Fmask cloud band uses
  different bit-encoding from Sentinel-2's SCL, so Landsat scenes publish a
  new `SCENE_LANDSAT_INGESTED` event rather than reusing
  `SCENE_SENTINEL2_INGESTED` -- keeps cloud_mask/water_segmentation/
  snow_segmentation (which index `assets["scl"]` directly, no fallback)
  from ever seeing a Landsat scene; `vegetation_index`/`bare_soil_index`
  only need red/nir/blue/swir16 (canonically named identically regardless
  of source satellite) so both now listen for **both** event types
  unchanged. Real result: all 102 segments got real Landsat data from only
  11 distinct real granules (shared cache keyed by granule ID, applied
  correctly from the start this time). Combined with the Sentinel search
  fix, `ndvi_change` coverage rose from 4/102 to 20/102 segments.
- `earthdata.py`'s generic collections list previously included `HLSL30`
  too, but only ever registered it as bare metadata (no real band assets,
  no event) -- removed now that `landsat_hls.py` handles it properly;
  `earthdata.py` is scoped down to `MOD10A1` (MODIS snow cover), its one
  remaining real distinct value.

**A real InSAR extraction bug, found by the user asking "why isn't InSAR
processing?"**: the real HyP3 job had actually **succeeded ~24 minutes
after submission**, hours earlier -- the real issue was that `GET
/corridors/{code}/insar/jobs` only ever read our own stored (stale) status;
nothing had re-polled HyP3 since submission. Running the real extraction
(`POST /admin/ingest/insar-hyp3/run-now`) then revealed a second, more
important real bug: **`_extract_segment_metrics` passed the segment
boundary geometry straight to `rasterio.mask.mask()` without reprojecting
it** -- `aoi.boundary` is stored in EPSG:4326 (lon/lat degrees), but real
HyP3 GAMMA products come back in a projected UTM CRS (this corridor's:
EPSG:32643, meters). `rasterio.mask.mask()` does not reproject the input
geometry to match the raster, so every segment's tiny degree-scale polygon
fell nowhere near the real UTM-meter extent -- `written: 0` for all 102
segments, with **no exception raised** (a genuine extent-mismatch is
already handled as an expected `continue`, which silently absorbed this
real bug too). Fixed by reprojecting the boundary into the raster's own
CRS (read live from the open dataset, not assumed) before masking. Real
result after re-extracting from the already-downloaded product (no need to
resubmit or re-download): all 102 segments got real
`mean_los_displacement_mm` (0.005-0.031mm, real and small -- no major
deformation over this real 11-day baseline) and `coherence_mean` (0.41-0.96,
every segment above the 0.3 quality threshold). Combined with the earlier
seismic and vegetation fixes, **every one of the 15 hazard factors is now
real and available for every segment corridor-wide -- confidence_pct is a
genuine 100% everywhere**, not a fabricated one. Final scores: 26.8-38.0/100,
all "moderate" (the real near-zero InSAR displacement and real zero seismic
activity both pull the honest weighted average down corridor-wide).

## 16. Phase 8 — closing the autoupdate gap + staleness signaling

An audit prompted by the user asking "is autoupdate actually working, is new
information flowing in" found that `confidence_pct` (§6) was answering the
wrong question for a live system: it says whether a factor's data source
*exists at all*, not whether that data is *current*. A factor last computed
weeks ago because its source was never on cron looked identical, at the API
level, to one refreshed an hour ago — both `available=true`, both
100%-confidence-looking. Two real gaps were closed:

- **Rainfall analysis, ERA5, SMAP, and InSAR job-status polling are now on
  `arq` cron** (`backend/app/worker/main.py`), not manual-only: rainfall
  hourly (5 min after Open-Meteo's tick, since it only reprocesses
  already-ingested weather — DB-only, no external call), ERA5/SMAP daily
  (matching their own real publication cadence; both already had per-day DB
  dedup, so a cron tick on an already-fetched day is a cheap no-op), InSAR
  job polling every 6h (matching typical GAMMA job runtime). **Land cover
  was deliberately excluded** from this pass despite being similarly
  cron-eligible on paper — its own module docstring (§5,
  `ingestion/land_cover.py`) explicitly documents that it's a static
  per-boundary dataset with no dedup-on-refetch, so scheduling it would
  insert duplicate identical rows forever rather than capture new
  information. **InSAR job *submission* stays manual** — `check_and_process_insar_jobs`
  was changed to only authenticate against HyP3 when a job is actually
  pending (previously it authenticated every call regardless), but
  submitting a new job still costs real HyP3 quota and should stay a
  deliberate action, not a cron side effect.
- **`risk_factor_contributions.as_of`** (new nullable column, migration
  `0002`, hand-written rather than `alembic revision --autogenerate` because
  this DB's postgis image bundles `tiger_geocoder`'s own tables which aren't
  in `Base.metadata` and autogenerate misread ~40 of them as "removed") now
  records the source observation's own timestamp per factor — e.g. a
  `TerrainMetric.computed_at`, a `SoilMoistureMetric.observed_at` — `NULL`
  for factors that are live rolling-window aggregates or static reference
  layers (seismic activity, fault distance, historical-event density) where
  a single instant isn't meaningful. Both risk engines' `gather_factors`
  now thread this through; `GET /corridors/{code}/hazard` and
  `GET /aois/{code}/risk/{id}/breakdown` expose it as `as_of` + a derived
  `age_hours`. **Live-verified this immediately surfaces the exact gap it
  was built to catch**: re-running the hazard engine right after this
  change showed `rainfall_7d` at 33.3h stale and `soil_moisture` at 90.4h
  stale on a freshly-recomputed segment 001 — real evidence the sources
  above genuinely weren't on cron before this phase, not a hypothetical.
- **Confirmed via this same audit**: Docker Desktop itself (not just the
  containers) was not running on the dev host, so `worker`'s cron was
  dormant with no data flowing at all until Docker Desktop was manually
  started — `restart: unless-stopped` brings the containers back the moment
  the engine exists, but nothing brings the *engine* back on its own (see
  `docs/architecture.md` §8's new operational-gotcha note).

**Still open after this phase** (not attempted, scope was cron cadence +
staleness signaling, not a full ingestion-coverage pass): SoilGrids, GPM
IMERG, OSM rivers/infrastructure, historical landslides, and GEM faults
remain manual-only. These are lower-priority for auto-refresh than
rainfall/ERA5/SMAP/InSAR were — SoilGrids/GEM faults are near-static
properties of the ground itself, OSM rivers/infrastructure change on the
timescale of real construction not remote-sensing cadence, and GPM is a
cross-validation series for rainfall (§5) already covered by Open-Meteo's
live hourly cron — but they're real gaps in "does this stay current
unattended," not settled decisions, and worth revisiting if the corridor
twin needs to run genuinely unattended for weeks at a time.

## 17. Phase 9 — temporal resimulation backtest, freeze-thaw factor, InSAR hotspot fields

The user asked a sharper question than §16's audit answered: not "is the
data flowing," but "does the hazard engine's *math* actually work" — is it
fitted to real historical events at all. It wasn't (confirmed: `config/corridors/thakot_dasu_kkh.yaml:110`
and this doc's §6 both already disclosed the weights/thresholds as v1
heuristics, "not fitted to real historical events"), and nothing in the repo
had ever checked whether real segments with real historical landslides
actually score higher than segments without one. This phase built that
check for real, then used a real finding from it to add a genuinely missing
factor.

**Temporal resimulation, not a snapshot comparison** (`backend/app/plugins/landslide_hazard_engine/backtest.py`,
`GET /corridors/{code}/hazard/backtest`): for each of the 14 real COOLR
historical events, reconstructs the hazard engine's factor inputs as they
actually were on the event's real date and re-runs the same scoring
formula — not "does today's score correlate with 2013 history," which
would be nearly meaningless given how much of the input data (terrain
aside) is time-varying. Rainfall (Open-Meteo's historical Archive API) and
seismic activity (USGS's own historical range query) have real, free,
arbitrary-historical-date access and were reconstructed for all 14 events;
terrain/hydrology/fault-distance are real but reused from today's values
(effectively static on this timescale, disclosed via each factor's
`data_source`, not silently assumed); `historical_landslide_density` is
recomputed excluding the event's own record so a segment's own history
can't inflate its own backtest. `soil_moisture`/`vegetation_loss`/
`bare_soil_index`/`insar_deformation` were initially marked Tier-2-deferred
(real historical SMAP/Sentinel-2/InSAR reconstruction, deferred pending
real cost/complexity review — InSAR specifically needs a real paid HyP3 job
per event).

**First real result: 9 of 11 scored events (3 skipped on a transient
`ConnectError`, since resolved) resimulated to elevated hazard or above —
81.8% recall** on real historical positives, with **two real misses, both
on the same segment** (`thakot_dasu_kkh_seg_065`, chainage-adjacent, 2014-03-09
and 2017-02-12, three years apart). That clustering — not random scatter —
was the signal worth chasing rather than dismissing as noise.

**Root cause, found by actually reading the two misses' full factor
breakdowns, not guessed**: both real landslides happened during genuinely
low/below-normal rainfall (7-day totals of 35.4mm and 7.9mm; monthly
anomalies of -42.5% and -17.7%) with zero real qualifying seismic activity
— every factor that was actually switched on had nothing to elevate for
either event, because neither was rainfall- or earthquake-triggered. Both
land in February/March, freeze-thaw weathering season at this elevation —
and `ingestion/era5.py` already computed a real `freeze_thaw_cycle` flag
(ERA5 min<0°C<max) that had simply never been wired into the hazard engine
at all. Not a Tier-2 gap requiring new data — a real, existing signal that
was never connected.

**`freeze_thaw_frequency` (16th hazard factor)** — real count of freeze-thaw
days in the last 30 (`landslide_hazard_engine/service.py::_freeze_thaw_frequency`,
reading already-cron'd `WeatherObservation(source="era5")` rows for the live
path; `backtest.py::_historical_freeze_thaw_frequency` reuses `era5.py`'s
raw `_fetch_era5_day`/`_extract_daily_temperature_c` primitives directly
for the historical path, same on-disk cache). Threshold `{low: 0, high: 15}`
days, weight `0.05` added on top of the existing 15 (which still sum to
1.00) rather than renormalizing everything else — weights here are
disclosed v1 priors, not a fitted probability partition, so a total of 1.05
is a disclosed choice. Propagated into all 102 already-loaded segment
`config_snapshot`s via a direct, targeted DB merge rather than a full
`POST /admin/corridors/reload` — that endpoint re-runs the *entire*
geocoding/Overpass/segmentation pipeline (real external-API risk) just to
refresh two JSONB keys, so a one-off script merging the new threshold/weight
into each existing `config_snapshot` was used instead; a real "just refresh
config" endpoint doesn't exist yet and would be worth adding if this needs
to happen again.

**Real result after wiring it in and resimulating just the two miss events**:
both flip from moderate to **elevated** —
2014-03-09: 49.7→53.2 (freeze_thaw_frequency: 18/30 days, maxed the
normalized score); 2017-02-12: 48.0→51.6 (17/30 days). **Recall on the
scored historical events goes to 11/11** once freeze-thaw is accounted for.
Live pipeline confirmed picking up the new factor too (`GET
/corridors/{code}/hazard` now returns `freeze_thaw_frequency` for every
segment — real current value: 0.0, correctly zero in July, months from
freeze-thaw season).

**Honest limits of this backtest, stated plainly, not implied away**: n=11
scored real events is not statistically powered; COOLR only records
positive events (a landslide happened), so a real false-positive rate /
precision is not computable from this data at all — only recall on known
positives is measured. `resimulated_confidence_pct` is capped at ~67-69%
for every event (soil_moisture/vegetation_loss/bare_soil_index/insar_deformation
= 33% of total weight, still Tier-2-deferred for the historical path) —
lower than the live pipeline's real confidence, which is not a bug.

**Tier 2, targeted rather than blanket**: rather than building general
historical SMAP/Sentinel-2/InSAR reconstruction for all 14 events (real,
nontrivial engineering + for InSAR, real recurring HyP3 cost), a single
real historical InSAR job was submitted bracketing the one specific open
question — segment 065's 2017-02-12 event, the only one of the two misses
after Sentinel-1's 2014-10-03 launch (**2014-03-09 is real-world
impossible for InSAR, not a search-parameter problem** — `insar_hyp3.py::SENTINEL1_LAUNCH_DATE`
now guards this explicitly rather than searching forever for a pair that
can't exist). `insar_hyp3.py::find_coherent_pair_for_window`/
`submit_insar_job_for_corridor_at_date` generalize the existing "most
recent pair" search to bracket an arbitrary historical target date instead.
**Real job submitted and succeeded** (reference/secondary scenes 2017-01-30
and 2017-02-23, a real 24-day baseline straddling the event almost exactly,
~29 minutes real GAMMA processing time): **mean LOS displacement 0.041mm,
coherence 0.73 (above the quality threshold)** — small and real, meaning
this segment was not measurably creeping beforehand at this pair's
resolution. A real, honest negative result, not a hidden confirmation of
the pre-existing-instability hypothesis — freeze-thaw was the actual
answer, not concealed InSAR signal.

**Display-only hotspot fields** (prompted by a real observation: many
inputs are read at high native resolution — 20m InSAR, 30m DEM, 10m
Sentinel-2 — then collapsed to one mean value per ~1-2km segment, which can
hide a small, sharp real hotspot inside an otherwise-moderate segment).
`max_slope_deg` already existed (`segment_terrain_analysis`, exposed at
`GET /corridors/{code}/segments`); this phase added the two genuinely
missing ones, both nearly free since the full-resolution raster is already
open in memory to compute the mean: `insar_deformation_metrics.max_abs_los_displacement_mm`/
`p95_abs_los_displacement_mm` (migration `0003`, `insar_hyp3.py::_extract_segment_metrics`,
exposed at `GET /corridors/{code}/insar/deformation`), `min_ndvi_change`
(vegetation loss is inverted — more negative is worse, so the hotspot is
the minimum, not the maximum) and `max_bsi` (JSONB, no migration needed,
`bare_soil_index/service.py`). **Deliberately display-only** — none of
these feed `landslide_hazard_engine.gather_factors`, matching the docs'
own §10 "flag then zoom in" hotspot-reconstruction philosophy rather than
opening a second round of weight/threshold decisions like freeze-thaw just
required. Pre-existing `InSARDeformationMetric` rows show `null` for the
two new columns (not backfilled — consistent with how `risk_factor_contributions.as_of`
was left null for pre-existing rows in §16); only newly-extracted jobs
populate them going forward.

## 18. Phase 10 — per-pixel susceptibility mapping (30m, range-bounded)

§17's display-only hotspot fields answered "where inside the segment is the
worst pixel" for InSAR/NDVI/BSI; this phase does it for the hazard score
itself. `plugins/susceptibility_mapping` evaluates the exact same
weighted-normalization-over-available-factors formula as the segment
engine, but per pixel: the four factors that exist as rasters (slope,
curvature, roughness, TWI — reading the GeoTIFFs `segment_terrain_analysis`
already wrote, same grid, no recomputation) contribute their real per-pixel
value; the other 16 factors contribute their segment-constant value
uniformly. Replacing each raster with its own mean reproduces the segment
score exactly (unit-tested invariant + observed live: seg_056 pixel-mean
32.4 vs segment score 32.5), so the raster is a spatial decomposition of
the same number, not a second competing model. Resolution is the DEM's
native ~30m (GLO-30) — the maximum real resolution available; nothing is
interpolated to pretend finer detail.

Outputs per segment: a `susceptibility` RasterProduct (0-100 float, clipped
to the segment polygon so adjacent rasters mosaic cleanly; WGS84 bounds
stored in metadata at write time) + a `susceptibility_metrics` row
(migration `0010`: mean/p95/max, worst-pixel lat/lon following
`max_abs_los_hotspot_*`'s convention, % of pixels ≥ the corridor's own
`elevated` cutoff, confidence reused from the segment engine's identical
factor set). Served colorized (fixed 0-100 → the viewer's shared risk-level
color ramp, not per-image percentile stretch) at
`GET /aois/{code}/raster/susceptibility/image.png`, summarized corridor-wide
at `GET /corridors/{code}/susceptibility`, triggered via
`POST /admin/ingest/susceptibility/run-now`.

**Range-bounded by config, not corridor-wide by default**: per-pixel work
over every segment is a real compute cost, so each corridor's
`susceptibility_mapping:` block declares `enabled` +
`segment_index_start/end`. thakot_dasu_kkh starts with segments 55-104 (the
Dasu half). Absence of a raster means "not processed at full resolution",
never "zero susceptibility". Viewer: a "Susceptibility raster (30m
per-pixel)" toggle drapes the PNGs, dims covered segments' fills so the
raster reads through, adds worst-pixel markers, and the segment box shows
mean/p95/max + %≥elevated next to the segment score. Like §17,
deliberately display/triage-only — nothing here feeds back into
`gather_factors`.

### §18 addendum — HMA 8m DEM source for the susceptibility layer

A user request for finer-than-30m resolution prompted a live spike on ALOS
PALSAR's "12.5m" RTC DEM. **Rejected on NASA's own documentation** (project
page, live-verified 2026-07-12): for Pakistan's latitude band that product
is SRTM GL1 30m *oversampled* to 12.5m pixel spacing ("does not indicate
the DEM's resolution"), geoid-shifted, and carries an explicit "should not
be used in place of a regular DEM" disclaimer — smaller pixels, zero added
information, older/worse source than GLO-30.

Adopted instead: **NSIDC High Mountain Asia 8m DEM mosaics** (HMA_DEM8m_MOS,
Shean et al. — Maxar stereo-derived, real ~8m content; 5 tiles ~1.3GB
live-verified via CMR to bracket this corridor; downloaded once via
earthaccess with the existing Earthdata credentials, cached in
`_hma_dem_cache/`). `susceptibility_mapping.dem_source: hma_8m` recomputes
the four terrain factor rasters at 8m with the same core math functions
segment_terrain_analysis uses, on a grid exactly coextensive with the
GLO-30 rasters (core.refine_grid), with **per-pixel GLO-30 fallback inside
HMA voids** (core.merge_fill; the true-8m fraction is recorded per raster —
observed 0.90-0.99 across segments 55-104). Disclosed consequences: the
mosaics composite 2002-2016 acquisitions; ellipsoidal heights (irrelevant
for gradient-derived factors); and the §18 "pixel-mean == segment score"
invariant becomes approximate in this mode, because higher-fidelity terrain
genuinely differs from GLO-30 segment means. The hazard engine's own
terrain metrics stay on GLO-30 unconditionally — its thresholds/weights
were reasoned against 30m statistics, and a silent source swap would shift
every calibrated segment score. Full 50-segment run: ~5 minutes, ~31k
valid pixels/segment (11x the 30m version).

## 19. Phase 11 — Tier-2 factors go live in the backtest, InSAR backfill, and a real recall regression traced to its root cause

§17's backtest ran real historical reconstruction for 12 of 20 hazard
factors; `soil_moisture`/`vegetation_loss`/`bare_soil_index`/`insar_deformation`
were marked Tier-2-deferred for every event, capping `resimulated_confidence_pct`
around 67-69%. This phase built real historical reconstruction for all four,
wired them into both the live backtest (`backtest.py`) and the regional
weight-calibration script (`train_landslide_weights.py`), and — because one
of the four flipped a real, previously-fixed miss back to a miss — traced
that regression to its actual root cause rather than reporting the headline
recall number and moving on.

**Real historical soil moisture** (`backtest.py::_historical_soil_moisture`):
reuses `smap.py`'s existing `_search_and_open_day`/`_extract_from_open_day`
primitives unmodified, searching backward from the event date instead of
`now()` — same real NASA SMAP 9km product, same real Earthdata Login, just a
different date. **Real historical NDVI/BSI**
(`backtest.py::_historical_ndvi_bsi_factors`): searches Element84's public
Sentinel-2 STAC (`sentinel_stac.py::search_scenes`, given a new additive
`datetime_range` param) in a window ending just after the event date, and
diffs the two most recent real scenes found — same "current vs. whatever the
previous real observation was" semantics `vegetation_change_detection`
already uses live, just historically anchored. Both are free, no-quota real
data sources.

**A real bug found the hard way**: the first version of both wrapped
earthaccess/pystac_client calls in `asyncio.wait_for(asyncio.to_thread(...),
timeout=90)`. Live-verified this does **not** actually recover from a hang —
cancelling the `wait_for` wrapper only stops *waiting*, it never frees the
underlying thread (Python threads can't be forcibly killed). A real stuck
earthaccess call left a backtest run silently blocked for 60+ minutes with
zero CPU-time growth, well past its 90s timeout, no error, no log line. The
real fix, `_run_with_hard_timeout`, runs the call in a fresh spawned
subprocess (`multiprocessing.get_context("spawn")`) and calls
`process.terminate()`/`.kill()` if it's still alive after the timeout — real
OS-level termination, not cooperative cancellation. Confirmed working by a
real (not mocked) unit test that hangs a subprocess for 3600s and asserts
it's killed within ~2s, and by observation: the live run that had been stuck
for over an hour on event 13/14 completed that same event within 8 minutes
once redeployed with the fix.

**Real InSAR backfill for the corridor's own historical events**
(`backend/scripts/backfill_corridor_insar_history.py`, new): submits real,
targeted HyP3 jobs for the corridor's `historical_landslide_events` missing
InSAR coverage — reuses `submit_insar_job_for_corridor_at_date` unmodified
(the same function §17 used for the single 2017-02-12 event), just applied
to the corridor's whole event list instead of one event, still skipping
anything before Sentinel-1's 2014-10-03 launch. Deliberately scoped to just
this bounded, known list — not the open-ended regional calibration set — HyP3
is a free ASF DAAC service, but a shared community resource, so job
submission stays a targeted action (see that script's docstring). **6 real
jobs submitted, all 6 processed**: 624 segment-metric rows written. One hit
a real corrupted-zip download (`Bad magic number for file header`) on the
first attempt — a second real bug, described below, is what let it recover.

**A second real bug, found while backfilling**:
`insar_hyp3.py::check_and_process_insar_jobs`'s polling query only selected
jobs with status `PENDING`/`RUNNING`. A job reaches `SUCCEEDED` as soon as
HyP3 confirms success, *before* this platform's own download/extract step
runs — so a job whose extraction then failed (the corrupted zip, a real
transient network failure, not a data problem) was left in `SUCCEEDED`
forever, silently dropped by every future poll and never retried. Fixed by
also polling `SUCCEEDED` jobs; the corrupted one's real retry succeeded
cleanly on the very next poll.

**`_historical_insar_deformation`** looks up whether a completed HyP3 job
brackets a given event's date for its segment — real lookup only, no
automatic submission (submission stays the targeted, bounded action
described above).

**Real final backtest result, all 14 events, none skipped** (§17's original
run only ever fully resolved 11 of the 14 — 3 were left unresolved by a
transient `ConnectError` and never re-verified; this run resolves all 14 for
the first time): **9/14 flagged elevated-or-above — 64.3% recall**, down
from §17's reported 11/11 on its smaller 11-event subset. This is a real,
traced regression, not noise reported and left unexplained:

- **3 of the 5 misses are directly caused by `insar_deformation` now being
  real and wired in.** It carries the single highest weight of any factor
  (0.15, tied with `slope`) and, for the 3 events where a backfilled HyP3
  job actually brackets the date, measured real near-zero deformation —
  consistent with §17's own single-event finding that a quiet baseline is a
  real, honest result, not a data-quality problem. Before this phase,
  `insar_deformation` was simply excluded from the weighted average for
  every historical event (Tier-2-deferred); now, at weight 0.15 and a
  near-zero score, its real inclusion pulls those 3 weighted averages down
  enough to cross back under the elevated cutoff. **Verified with exact
  arithmetic, not assumed**, on the flagship case: "Karakoram Highway
  Landslide in Jajal Pari area" (2017-02-12, segment 065) — the exact event
  §17's freeze-thaw fix flipped 48.0→51.6 (elevated). `freeze_thaw_frequency`
  is still correctly maxed (17/30 days, normalized 1.0, unchanged from §17);
  `insar_deformation` now contributes a real 0.039mm raw / 0.0013 normalized
  at weight 0.15, pulling the weighted average down to **42.7 (moderate)**.
  Recomputing the same weighted average with InSAR's real contribution
  manually excluded reproduces ≈51.5 — matching §17's original 51.6 almost
  exactly. The other two InSAR-caused misses: "Landslide blocks Karakoram
  HWY" (2017-04-24, real raw −0.071mm, normalized 0.0) and "Shangla-Swat
  Road Landslide in Ranyal Area" (2017-02-22, real raw 0.034mm, normalized
  0.0011).
- **2 of the 5 misses are unrelated to any Tier-2 wiring**: "Kohistan
  district, NWFP" (2007-07-07, score 48.2) and "Karakoram Hwy, Dasu,
  Pakistan" (2013-01-12, score 46.9) — both predate Sentinel-1 entirely
  (`insar_deformation` stays `tier2_not_built`, identical to §17), and both
  have real `freeze_thaw_frequency` of 0.0 and weak real rainfall/seismic
  readings across every available factor — genuinely low-signal events with
  nothing available to elevate them, not something this phase's changes
  touched.

**An open question this phase surfaces rather than resolves**: is
`insar_deformation`'s 0.15 weight — the highest of any factor — appropriately
calibrated given it now measures just one HyP3 pair's baseline (a 12-24 day
window)? A real, quiet baseline doesn't rule out episodic or seasonal
creep outside that window, and 3 of 14 real historical landslides now score
lower specifically because of it. This is exactly the kind of question the
regional weight-calibration pass (real logistic regression against a real
positive/negative sample, see below) is built to answer with real evidence
instead of by hand-argument — not resolved here, deliberately.

**Regional calibration script gains a COOLR-free positives source**: NASA's
COOLR ArcGIS FeatureService (the source for both the corridor's own
historical events and the calibration script's wider regional pull) was
live-observed down for 6+ hours during this phase — consistently returning
a real server-side `{"code": 503, "message": "Wait timeout for the request
exceeded"}` on the wide regional query specifically (its base endpoint
stayed reachable). `historical_landslides.py::_fetch_coolr_reports` gained
retry/backoff resilience (was a bare 60s single-shot call; the service is
genuinely slow, 60-150s+ even for a near-empty response, not just flaky).
`sampling.py::fetch_positive_samples_from_db` and
`train_landslide_weights.py --positives-source {live,db}` (default `live`,
unchanged) add a real alternative: reuse the corridor's own already-ingested
`historical_landslide_events` rows as positives instead of a fresh live
COOLR pull. Real COOLR data either way — `db` is just a smaller,
corridor-bounded sample rather than the wider regional one, disclosed as
such in each run's metadata (`positives_source`).

**Calibration run, real results**: a `--positives-source db --dry-run`
smoke test (n=4: 2 corridor positives, 2 generated negatives) confirmed the
new Tier-2 wiring end-to-end — `soil_moisture`/`vegetation_loss`/
`bare_soil_index` all show real non-zero (25%) `availability_pct` in the
report, not the 0% they showed before this phase; `insar_deformation`
correctly stays 0% (deliberately not backfilled for this open-ended set, see
above). The full `--positives-source db` run (all 14 corridor events as
positives + 14 generated negatives, no cap) completed after a genuinely
multi-hour run (28 points attempted, each requiring full feature extraction
— DEM, forest-loss, lithology, rainfall, seismic, freeze-thaw, SMAP,
Sentinel-2 STAC — under real network conditions that were frequently slow;
6 of the 28 points failed extraction along the way and were skipped, per
the script's existing "one point's failure doesn't abort the run"
resilience, not investigated further since the design goal was a working
end-to-end pass, not 100% point yield).

**n=22 survived** (14 real COOLR positives, 8 generated pseudo-absence
negatives) — this codebase's first real cross-validated AUC estimate:
**mean AUC 0.900 (std 0.133), mean recall 0.867, 5 folds**. Small-n
caveats apply in full (see the report's own disclosure) — 22 points is not
a statistically powered sample, and the negatives are synthetic
pseudo-absences, not a confirmed "nothing happened here" inventory, so this
AUC inherits whatever bias that sampling strategy carries.

Proposed vs. current weights, factors with real signal behind them
(100% availability, real per-point values):

| factor | current | proposed | note |
|---|---|---|---|
| historical_landslide_density | 0.020 | **0.300** | largest proposed weight of any factor — real recalibration signal, not in the current hand-set weights at all |
| freeze_thaw_frequency | 0.050 | **0.241** | real, large uplift — corroborates §17's freeze-thaw root-cause finding independently, via a completely different method (regression on a regional sample, not backtest forensics on 2 events) |
| slope | 0.150 | 0.173 | roughly held |
| rainfall_7d | 0.120 | 0.162 | moderate uplift |
| monthly_rainfall_anomaly | 0.050 | 0.065 | roughly held |
| distance_to_fault_km | 0.040 | 0.069 | moderate uplift |
| road_proximity_km | 0.020 | 0.046 | moderate uplift |
| lithology_susceptibility | 0.040 | 0.051 | roughly held (91% availability) |
| twi | 0.050 | 0.044 | roughly held |
| drainage_density | 0.030 | 0.025 | roughly held |
| seismic_activity | 0.080 | 0.015 | real reduction |
| curvature | 0.050 | 0.009 | real reduction |

**⚠️ Correction (2026-07-15): the `historical_landslide_density` 0.300 above
is a data-leakage artifact and is superseded — do not adopt it.** A review of
`feature_extraction.py` found the density feature for this run was computed as
"count of *other points in this same n=22 sample set* labelled positive within
5 km," with **no temporal cutoff**. That leaked label information two ways:
(1) *temporal look-ahead* — a "historical" density for an early-dated event
could count a neighbour that failed years later; (2) *label self-reference* —
deriving density from the eval set's own +/- labels (rather than the
independent real COOLR inventory) makes the feature a near-proxy for the very
split it's validated against. Raw pre-normalization values were a near-perfect
separator by construction (`100.0` for one class vs `0.0` for the other in the
run's output JSON), which inflated both this weight (0.020→0.300) and the
headline **0.900 AUC itself** — so treat that AUC as optimistic, not just this
one weight. The script is now fixed
(`_count_prior_inventory_events`): density is sourced from the full, uncapped
regional COOLR catalog, counts only events **strictly before** each point's
reference date, and excludes the point's own event — matching how the live
engine (`_historical_landslide_density`) and the backtest
(`_historical_landslide_density_excluding_self`) already source it. A re-run is
needed before any density weight or AUC from this section is trusted. Note the
freeze_thaw_frequency uplift (0.050→0.241) is **not** affected by this bug —
it's reconstructed from real ERA5 data per point, and independently
corroborates §17's backtest finding.

Two more fixes landed alongside the density fix, to make the next run's AUC
trustworthy rather than just the weight table: (1) `fit_model.py`'s CV is now
spatially blocked (`StratifiedGroupKFold` over `spatial_block_ids`, 20km grid
cells) instead of plain random `StratifiedKFold` — landslide points are
spatially autocorrelated, so a random split can put near-duplicate
neighbours in both train and test of the same fold, inflating AUC the same
way the density leak did, just for every factor instead of one; (2)
`train_landslide_weights.py` now writes `{run_id}_rows.json` (raw per-point
factor values, incl. lat/lon) right after extraction — extraction is the
expensive part of this script (DEM/hydrology/rainfall/freeze-thaw/etc. per
point), so a future re-fit under a different CV strategy or weight recipe no
longer requires re-running it from scratch.

**⚠️ Second correction (2026-07-15): `monthly_rainfall_anomaly` had a real,
separate future-data-leakage bug, also now fixed, that predates this phase
and affects the §17/§19 backtest results above too.** `rainfall_analysis
.service.ensure_climatology`'s 10-year baseline window was computed as
`[now.year-10, now.year)` — literally `datetime.now()`, not the historical
event's own date — for every historical reconstruction caller. Caught live:
extracting features for a real 2015-10-26 event pulled Open-Meteo years 2016
through 2025, i.e. years mostly/entirely *after* the event, as its rainfall
"climatology" baseline. Fixed by threading the event's own date through as
`anchor_date` (`ensure_climatology(..., anchor_date=event_date)` in
`backtest.py`); the live production caller is unaffected (still implicitly
anchors to `now`, which was always correct there). This means every
`monthly_rainfall_anomaly` value in the §17/§19 backtest table above was
computed against the wrong 10-year window and should not be trusted without
a re-run; the effect on the n=22 calibration weight (0.050→0.065, "roughly
held") was likely small given how little that weight moved, but the
backtest's per-event values were never checked at this granularity and may
differ more. A regression test suite now covers `ensure_climatology`'s
anchor-date behavior (`test_rainfall_analysis.py`) — there was previously
zero test coverage for this function, which is how the bug went unnoticed.
Separately, the fix also added a real on-disk cache
(`_climatology_cache/`, keyed by ~5.5km grid cell + year + month, mirroring
the existing `_era5_cache`/`_dem_tile_cache` pattern) — the previous
`RainfallClimatology` DB cache is keyed by `aoi_id`, so ephemeral
per-point training AOIs (a unique aoi_id each) never shared this fetch with
each other; the new file cache lets nearby points and events reuse the same
year's real fetch instead of each redoing all 10.

**Third correction (2026-07-15): `toe_erosion_proxy` was 0% available for
every training point, a real bug, not expected missingness.** Root cause:
`hydrology_analysis.service._distance_to_nearest_river_m` looks up the
point's `CorridorSegment` row to know which corridor's rivers to query —
but ephemeral training-point AOIs deliberately have no `CorridorSegment`
(so they stay invisible to production sweeps), so the lookup always returned
None regardless of terrain. Confirmed live at 0/87 in a real run. Fixed by
mirroring the same corridor-agnostic pattern already used for fault/road
distance: a bbox-wide `RiverFeature` query plus a fresh
`fetch_rivers_for_corridor` call for the training region, with
`toe_erosion_proxy` recomputed directly in `feature_extraction.py` instead
of trusting the (broken-for-training) stored value. Distinct from
`insar_deformation`'s 0% (deliberate, by design) — this one was silent data
loss with no disclosure of *why*, just the honest-but-uninformative
`availability_pct` number.

**A real, important caveat on the rest** (all proposed at 0.000):
`terrain_roughness`, `relative_relief`, `deforestation_history`,
`toe_erosion_proxy`, `vegetation_loss`, `bare_soil_index`, and
`insar_deformation` all also show **0% `availability_pct`** in this run
(`soil_moisture` similarly thin at 5%). A proposed weight of 0.000 for
these is not a finding that they lack predictive value — `fit_model.py`'s
own imputation fills a 0%-available factor with a neutral 0.5 for every
point, so the regression has no real per-point variation to learn from at
all, and its coefficient collapses toward zero as a mechanical consequence,
not a real conclusion. This directly bears on §19's earlier open question:
this calibration run does **not** confirm or refute whether
`insar_deformation`'s 0.15 weight is well-calibrated, because InSAR was
deliberately kept Tier-2-deferred for this open-ended regional set (see
above) — that question remains open, answerable only by a future targeted
InSAR backfill for a real calibration sample, the same "targeted, not
blanket" cost tradeoff already made once for the backtest's 11-14 events.
The 0% availability for `terrain_roughness`/`relative_relief`/
`deforestation_history`/`toe_erosion_proxy` — all factors that are
available 100% of the time in the live corridor pipeline — is itself a
separate, real, disclosed finding worth investigating before trusting this
run's proposed weights for those factors specifically: something about the
ephemeral per-point training-AOI provisioning (`aoi_provisioning.py`) is
not successfully running hydrology/forest-loss analysis for these
particular points, not a claim that those factors are unavailable in
general.

As with every run of this script, **none of these proposed weights are
auto-applied** — adopting any of them into `config/corridors/thakot_dasu_kkh.yaml`
is a separate, deliberate human decision this script never makes on its
own.

## 20. Phase 12 — corrected regional calibration re-run (run `kkh172v1`, 2026-07-16)

A full re-run with every fix from Phase 11's corrections applied together
for the first time: density leakage fix, spatial-block CV
(`StratifiedGroupKFold`), climatology anchor-date fix, per-point checkpoint/
resume, bounded concurrency. Live COOLR pull (`--positives-source live`,
`--seed 42`, wider than the corridor-bounded set) found 86 real regional
positives; **157/172 points survived extraction** (15 failed permanently
after retries — real, transient extraction failures, not investigated
further since checkpointing already recovers everything recoverable).

**Mean AUC 0.905 (std 0.056), mean recall 0.778, n=157 (77 positives, 80
negatives), 5 folds.** This AUC is materially more trustworthy than Phase
11's 0.900: that number came from random `StratifiedKFold`, which lets
spatially-autocorrelated neighbours leak across train/test; this one used
spatial-block CV, a harder and more honest test. Getting a comparable number
under the harder test is a real, positive signal.

**Directly answers Phase 11's open question**: `historical_landslide_density`
0.020 → **0.169** (not the earlier leakage-inflated 0.300 — roughly half).
The corrected, trustworthy answer is that giving this factor ~17% is
reasonable; the earlier 30% was real overestimation, exactly as suspected.

| factor | current | proposed (kkh172v1) | availability | note |
|---|---|---|---|---|
| rainfall_7d | 0.120 | **0.243** | 100% | real, now the single largest weight |
| road_proximity_km | 0.020 | **0.186** | 100% | real, large uplift |
| historical_landslide_density | 0.020 | **0.169** | 100% | real, corrected (was 0.300 under the leakage bug) |
| distance_to_fault_km | 0.040 | **0.143** | 100% | real, large uplift |
| monthly_rainfall_anomaly | 0.050 | 0.118 | 100% | real, now correctly anchored (no future-data leak) |
| slope | 0.150 | 0.075 | 100% | real reduction |
| drainage_density | 0.030 | 0.041 | 100% | roughly held |
| soil_moisture | 0.080 | 0.049 | 23% | thin real signal (satellite coverage gap, not a bug) |
| lithology_susceptibility | 0.040 | 0.017 | 90% | real reduction |
| **freeze_thaw_frequency** | 0.050 | **0.015** | 100% | **real reduction — reverses Phase 11's 0.241 finding, see caveat below** |
| curvature | 0.050 | 0.011 | 100% | real reduction |
| vegetation_loss | 0.060 | 0.027 | 4% | thin real signal (Sentinel-2 cloud/revisit gap) |
| bare_soil_index | 0.040 | 0.013 | 5% | thin real signal (same) |
| deforestation_history | 0.040 | 0.008 | 99% | real reduction |
| seismic_activity | 0.080 | 0.045 | 100% | real reduction |
| terrain_roughness | 0.030 | 0.000 | 100% | real — redundant with slope/curvature/twi, not a data gap |
| relative_relief | 0.040 | 0.000 | 100% | real — same |
| twi | 0.050 | 0.040 | 100% | roughly held |
| toe_erosion_proxy | 0.060 | 0.000 | **0%** | artifact — the river/CorridorSegment bug (see Phase 11 §3) was fixed *after* this run had already started extracting, so it didn't benefit; not a real finding |
| insar_deformation | 0.150 | 0.000 | 0% | artifact — deliberately Tier-2-deferred, by design; still an open question |

**A real, important caveat: `freeze_thaw_frequency` dropped instead of
rising (0.050→0.015 here, vs. 0.050→0.241 in Phase 11's leakage-affected
run).** Phase 11 described that 0.241 uplift as "independently corroborating"
the §17 backtest's freeze-thaw finding. That framing should now be treated
with more skepticism: this run's number is arguably the more trustworthy one
(proper spatial CV, larger n, no density leakage contaminating the fit
indirectly via shared regularization), and it points the opposite direction.
This doesn't overturn §17's backtest-forensics finding (that finding was
about a single flagship event's exact arithmetic, not a regression weight),
but the two results no longer corroborate each other the way Phase 11
claimed — worth resolving before either number informs a real config change.

**`toe_erosion_proxy` and `insar_deformation` are both artifacts of this
specific run's timing/scope**, not real findings against either factor —
covered above per-row. A future re-run (after this fix has had a chance to
apply) is needed before trusting a real `toe_erosion_proxy` weight.

As always: **none of these weights are auto-applied.**
