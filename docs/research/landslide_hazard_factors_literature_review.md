# Landslide Hazard Scoring Factors and Enhancements — Literature Review

Reference notes for [`landslide_hazard_engine`](../landslide_corridor_architecture.md).
Reviews recent research on multi-factor landslide hazard models, organized by
factor category (terrain, rainfall, ground, deformation, freeze–thaw,
seismic/structural), and highlights data-fusion and weighting strategies. Each
factor the engine computes is grounded in real data (DEM, precipitation,
InSAR, ERA5) combined into a score; the studies below validate or suggest
improvements to these factors and their integration.

## Terrain Metrics (Slope, Curvature, Roughness, Relative Relief)

Digital-Elevation-Model (DEM)–derived metrics are core to susceptibility
models. Slope is almost always the top predictor: studies repeatedly find
steep gradients correlate with landslides. Lee et al. (2014) list slope
gradient, aspect, terrain roughness, slope roughness, and curvature as
primary causative factors in Taiwan. Remote sensing workflows routinely
derive slope, plan/profile curvature, and terrain roughness (often measured
as "relative elevation" or topographic ruggedness) from 30 m DEMs — our
"terrain" group matches these directly; "terrain ruggedness (relative
elevation)" is the same concept as `relative_relief`. In practice, ArcGIS or
open-source tools (e.g. GRASS `r.slope`, `r.slope.aspect`, `r.surf.ruggedness`)
compute these inputs.

Ma et al. (2024) found slope and curvature dominate in long-term
freeze–thaw models as well as rainfall models. Where available, high-
resolution DEM (1–5 m) can yield more accurate curvature or roughness
measures; even coarse DEM-derived slope has strong predictive power. Other
works incorporate slope units (contiguous drainage-based zones) to better
capture terrain structure.

**Recommendation:** continue using slope, multi-scale curvature, surface
ruggedness and relative relief — well-supported by literature; normalize/scale
before weighting.

## Rainfall Factors (7-day Total, Rainfall Anomaly)

Heavy rain is the most common trigger for landslides. Our engine uses 7-day
rainfall (`rainfall_7d`) and a monthly anomaly (`monthly_rainfall_anomaly`).
Caleca et al. (2024) found a rainfall anomaly variable (current event vs.
historical record) was the single most important predictor in a landslide
model, dominating susceptibility mapping under extreme events. Hybrid models
often use multi-day cumulative rainfall (7- or 30-day totals) to capture soil
wetting; operational warning systems commonly use 7-day accumulation because
it balances antecedent wetness against delay. Frequency-ratio studies show
7-day totals reflect intermediate soil buildup better than very short
windows. Advanced models use dynamic thresholding (Gamma/GPD distributions
for normal vs. extreme rains) to adapt thresholds in real time.

**Recommendation:** calibrate the anomaly factor on local historic records,
e.g. `anomaly = (7-day total) / (median or threshold from long-term
climatology)`.

## Ground / Soil Conditions

### Soil Moisture
Wetter soils have lower shear strength. Ray et al. (2010) argue remote
sensing of soil moisture is "necessary for a successful landslide hazard
mitigation program," showing satellite surface-soil moisture (AMSR-E)
produces susceptibility maps very similar to modelled hydrologic
simulations: "as soil moisture increases, slope stability decreases."
Supports `soil_moisture` as both a direct trigger and a cumulative index.
Consider SMAP/SMOS microwave products or ERA5-Land soil moisture layers, and
storing a moving average or anomaly (analogous to the rainfall anomaly).

### Vegetation Loss and Bare Soil
Vegetation stabilizes slopes (root reinforcement) and its loss signals
exposure. Li & Duan (2024) emphasize vegetation's impact on soil properties
and slope stability. Landslides occur preferentially in areas of low or
declining NDVI; Sentinel-2 NDVI-differencing analyses identify post-slide
areas as vegetation loss ("red") coinciding with mapped landslides.
`vegetation_loss` can be derived from NDVI time-series (negative anomaly or
recent drop). `bare_soil_index` (BSI) or similar band-ratio indices detect
exposed soils after a slide — Sentinel-Hub scripts combine BSI with
NDVI/NDWI to flag debris; Ariza et al. show BSI distinguishes bare slide
scars from vegetation.

### Drainage Density
Dense stream networks convey water quickly, triggering bank erosion or
pore-pressure increases. A Himalayan case study found drainage density the
most triggering factor; high drainage density correlates with increased
surface runoff, pore-water pressure, and reduced shear strength. An
Ethiopian study (10 factors) found steep slopes combined with high drainage
produce the highest hazard.

### Toe Erosion Proxy
Toe erosion (bank undercutting by rivers) is less commonly parameterized but
recognized as a cause — USGS: "Flooding may cause landslides by undercutting
banks of streams and rivers." `toe_erosion_proxy` could be estimated via
distance-to-channel thresholding (flagging slope faces abutting a river
raster cell), weighted by proximity to large/fast-flowing streams or recent
flood history. No dedicated published metric exists; remains heuristic.

## Deformation (InSAR)

InSAR ground deformation is a powerful early-warning signal, detecting slow
landslide creep or pre-failure deformation at mm-level precision. Ma et al.
(2024): wide-area InSAR can "continuously track landslide displacements,
allowing it to distinguish between stable and unstable landslides,"
detecting potential, reactivated, and slow-moving slides. Recent work applies
deep learning to raw InSAR fringes (e.g. InSAR-YOLOv8) for auto-detection,
though the scorer only needs motion magnitude.

Operationally: SBAS/InSAR velocity maps (e.g. Sentinel-1 SBAS processing).
Active slides often show >5–10 mm/yr creep; a threshold (e.g. >3 mm/yr) can
flag hazard. `insar_deformation` should score higher where InSAR velocity is
anomalous — InSAR complements static factors by identifying slopes already
moving.

## Freeze–Thaw Cycles (Temperature)

Seasonal freeze–thaw cycles destabilize soils, especially in permafrost or
alpine zones. `freeze_thaw_frequency` counts daily freeze–thaw events over 30
days (ERA5 temperature, crossing 0°C). Guo et al. (2024): "repeated
freezing… and thawing… lead to soil structure damage and attenuation of
mechanical property, which may eventually lead to landslides." Their Tibetan
Plateau susceptibility model (air temperature, rainfall, terrain) found
freeze–thaw-related climate factors among the dominant influences. Sudden
thaws after freezes can trigger slides even without permafrost (e.g. PNW
1996 event).

**Recommendation:** keep `freeze_thaw_frequency`. Future enhancement: add
snowmelt (RS snow-depth products), since rapid melting combined with freeze
cycles greatly increases saturation.

## Seismic / Structural Factors

### Seismic Activity
Earthquakes are well-known triggers. `seismic_activity` should reflect
recent seismicity rate or ground acceleration. PNSN: "strong earthquake
ground shaking greatly increases the likelihood of landslides." Consider
incorporating local seismic hazard (NGA, GEM catalogs/models) — peak ground
acceleration (PGA) or a seismic hazard index, or distance-weighted counts of
recent quakes. Literature often combines static susceptibility with a
seismic intensity factor (e.g. Arias intensity).

### Distance to Faults
Proximity to active faults captures tectonic disturbance. Ding et al.
(2025): 86.8% of landslides in their Chinese study occurred within 300 m of
faults; faults are "primary factors" in triggering slides. `distance_to_fault_km`
(from the GEM Global Active Faults DB) — shorter distance implies higher
hazard; weighting can use observed thresholds (e.g. <1 km = high, 1–5 km =
moderate).

### Historical Landslide Density
Previous landslides strongly predict future ones. PNSN: "Landslides tend to
occur where landslides have happened previously." Nearly every susceptibility
study includes an inventory overlap or kernel density factor.
`historical_landslide_density` captures this — avoid circularity between
training and validation inventories, but empirically it improves mapping and
early warning.

## Data Fusion and Feature Weighting

Modern models increasingly fuse heterogeneous data via ML or multi-criteria
techniques rather than hand-tuned scores:

- **Ensemble ML (RF, XGBoost, CNNs):** learn factor weights from historical
  data. Lu et al. (2025) coupled Frequency-Ratio with Random Forest across
  nine factors (slope, NDVI, etc.), using SHAP to interpret influences.
- **Spatial clustering / weighting:** Xingfu et al. (2025) used Deep
  Embedding Clustering to segment regions by similar conditions, applying
  per-zone rainfall thresholds — suggests clustering by geology/landform and
  calibrating weights per cluster.
- **Multi-criteria analysis:** AHP (expert-judgment weights) and FR
  (data-derived weights) still appear in recent literature; hybrid AHP+FR or
  AHP+optimization schemes exist where accuracy is critical.

Our weighted sum is effectively a linear model whose weights could be fit via
logistic regression or boosting on the 16 features rather than chosen
arbitrarily, with SHAP to audit which factors drive the result. Best
practice: normalize each input and consider nonlinear transforms (Gaussian
filter on rainfall, TWI from drainage density) so all factors contribute
meaningfully. Deep-learning fusion (e.g. Wang et al. 2026, CNN+Transformer
"PLGS-Net") shows spatial context/grouping of factors matters, though such
models need large training sets. A lighter step: ensemble our score with a
small RF trained on past landslides.

## Model Validation and Benchmarking

Validate against known landslides using ROC/AUC and hit-rate metrics. An
Ethiopian Gidabo weighted-overlay study achieved 84.3% overall accuracy
against field-verified slides; a Sikkim AHP study reached AUC ~0.73; recent
ML models often report >0.9 AUC on test sets. Split any inventory into
train/validation (or cross-validate) and compute AUC / true-positive rates.
Spatial metrics such as "% of observed slides falling in top-ranked zones"
are also used (e.g. "76% of landslide points in high-risk class").

**Benchmarking suggestions:**
- Compare against simpler indexes (slope+rainfall only) to quantify gain from
  additional factors.
- Compare against published susceptibility maps in similar terrain.
- Use temporal testing where possible (train on older slides, test on newer
  events) to evaluate forecasting skill.
- Calibrate weights to maximize AUC or similar metrics, but guard against
  overfitting (plausible weight ranges, regularization).

## Additional Research: Factor Expansion & Weight Calibration (2026-07)

A follow-up literature batch identified four factors with published
predictive value that the engine does not yet model — land cover/deforestation
history, Topographic Wetness Index (TWI), lithology, and infrastructure
(road) proximity — plus a broader comparison of factor-weighting/fusion
methods. This section extracts the relevant findings and maps them onto what
is actually being built (see the implementation plan referenced at the
bottom of this section).

### Table 1 — Factor computation: current vs. improved, by factor

| Factor | Current data/method | Improvement | Open data/tool | Notes / citation |
|---|---|---|---|---|
| Slope/Curvature | Copernicus DEM GLO-30, standard gradient/kernel | High-res DEM (NASADEM/MERIT), multi-scale filters | NASADEM, USGS GLO-30, GDAL/SAGA | Lee et al. (2014) |
| Terrain Roughness | Single-scale TRI | Multi-scale ruggedness, fractal roughness | SAGA GIS TRI, GDAL | — |
| Relative Relief | DEM local min–max | Adaptive window size, relief energy | NumPy raster scripts | — |
| Rainfall 7d | Open-Meteo (GPM IMERG-derived) | IMERG v7, MSWEP, CHIRPS blending, gauge-corrected products | GPM IMERG, MSWEP (Beck et al., 2019) | — |
| Monthly Anomaly | Real 10yr Open-Meteo Archive climatology, day-fraction-prorated (already matches best practice) | Multi-source climatology (CHPclim), dynamic baseline | CHIRPS, ERA5-Land climatology | Caleca et al. (2024) |
| Soil Moisture | SMAP 9km/3km raw reading | SMAP L4 root-zone, fused SMAP+ERA5 (CCI) | NASA SMAP L4, ESA CCI-SoilMoisture | Ray et al. (2010) |
| Vegetation Loss | Sentinel-2 NDVI change (2-scene diff) | Multi-date NDVI, burn indices (dNBR) | Sentinel-2 (ESA SNAP), USGS Burn Scar | — |
| Bare Soil Index | Sentinel-2 BSI | Differential BSI | Sentinel-2 bands | — |
| Drainage Density | DEM-derived channel network | HydroSHEDS/MERIT Hydro network | MERIT Hydro | — |
| Toe Erosion Proxy | Distance-to-river heuristic | Stream power index | HydroSHEDS river network | USGS landslide handbook |
| InSAR Deformation | Hyp3 SBAS (Sentinel-1) | Combine SBAS+PS, tropospheric filters, future NISAR | Sentinel-1 archive; StaMPS/ISCE | Ma et al. (2024) |
| Freeze–Thaw | ERA5 min/max crossing 0°C | Higher-res reanalysis (ERA5-Land), soil-state models | ERA5-Land, CHELSA | Guo et al. (2024) |
| Seismic Activity | USGS catalog, magnitude/distance/time decay | Peak ground acceleration, probabilistic shake maps | USGS, GEM seismic hazard | — |
| Dist. to Fault | GEM Global Active Faults, 2D distance | 3D distance to mapped fault plane | GEM Fault DB | Ding et al. (2025) |
| Historical Density | COOLR events near this corridor only (~5) | Global/regional inventories | NASA COOLR (global), USGS/UGLC | — |
| **TWI** *(new)* | — | `TWI = ln(flow_accum / tan(slope))` from existing DEM/flow-accumulation output | Derived from data already fetched (Copernicus DEM) | Beven & Kirkby (1979) origin; ranked top-tier in recent ML susceptibility studies |
| **Deforestation history** *(new)* | — | Cumulative tree-cover loss over a lookback window | Hansen Global Forest Change (treecover2000 + lossyear) | Deforestation up to 5–7yr prior raises landslide risk ≈16%; land-use inclusion improved model accuracy ≈8% in cited studies |
| **Lithology** *(new)* | — | Rock-type → susceptibility class lookup | OneGeology WMS (spike required — coverage unverified for northern Pakistan) or GLiM 0.5° as disclosed-coarse fallback | Weak/clay lithologies have higher slide rates |
| **Road proximity** *(new)* | — | Distance to nearest road (cut-slope disturbance proxy) | OpenStreetMap (Overpass) | Field studies show roads enhance slide susceptibility |

### Factor Weighting & Fusion — method comparison

| Approach | Pros | Cons | Tooling |
|---|---|---|---|
| Statistical (logistic regression, Weight-of-Evidence, Frequency Ratio) | Interpretable, fast, works with low data, weight vector directly auditable against current hand-set priors | Assumes linear/bivariate effects, misses interactions | `sklearn.linear_model`, `statsmodels`, or GIS overlay for WoE |
| Machine learning (Random Forest, XGBoost, DNN) | Captures non-linear interactions, often higher raw accuracy | Opaque without SHAP, prone to overfitting on small n, hard to compare against the existing linear weighted-sum engine | `scikit-learn`, `xgboost` |
| Bayesian (Bayesian Network, WoE-as-Bayesian) | Probabilistic output, handles missing data natively | Complex to train, needs prior specification | `pgmpy`, `bnlearn` |
| Physically-informed ML | Embeds known physics (e.g. Newmark sliding), reduces data needs | Needs an accurate physical sub-model | e.g. CNN on DEM+rainfall with Newmark inertia as a feature |

**Why this codebase's calibration work (see the linked implementation plan)
uses L2-regularized logistic regression, not RF/XGBoost or a full ML
model-swap:** the regional training set is still small (a handful to low
hundreds of COOLR points plus generated pseudo-absences, not the thousands
typical ML papers train on), and a linear weight vector can be directly
compared against — and reported alongside — the current hand-set
`landslide_hazard_weights`, preserving the transparent per-factor
contribution breakdown (`RiskFactorContribution`) this codebase already
commits to. An opaque RF/XGBoost model would replace that auditability for
an accuracy gain that isn't verified to materialize at this sample size —
not a trade worth making by default here.

### Condensed roadmap

Mapped onto the actual implementation phases (see
`landslide_hazard_engine` change history / PR description for the concrete
plan) rather than the batch's original generic phase list:

1. **Schema + ingestion** — new `TerrainMetric.mean_twi` column,
   `ForestLossMetric`, `LithologyMetric`, `RoadFeature` tables; new
   `forest_loss.py` (Hansen GFC), `lithology.py` (OneGeology spike, GLiM
   fallback), `osm_roads.py` ingestion modules.
2. **Factor computation** — TWI derived from already-computed flow
   accumulation (near-zero marginal cost); deforestation/lithology/road
   accessors added to `landslide_hazard_engine/service.py`.
3. **Config rollout** — new threshold/weight entries added to
   `config/corridors/thakot_dasu_kkh.yaml`, propagated via the existing
   corridor-reload mechanism (same pattern used when `freeze_thaw_frequency`
   was added: weight sum increases, disclosed, not renormalized).
4. **Weight calibration** — **built** (`backend/scripts/train_landslide_weights.py`
   + `landslide_training/`): pulls positives (a regional COOLR sample by
   default, or `--positives-source db` to reuse the corridor's own
   already-ingested `historical_landslide_events` when COOLR's regional
   ArcGIS query is degraded/unavailable — live-observed down for 6+ hours
   during Phase 11), generates buffered random pseudo-absence negatives,
   reconstructs all 20 factors per point (reusing `backtest.py`'s
   historical-reconstruction functions for the time-dependent ones,
   including the Phase 11 soil_moisture/vegetation_loss/bare_soil_index
   additions — `insar_deformation` deliberately stays Tier-2-deferred for
   this open-ended set, see Phase 11), fits L2-logistic regression with
   cross-validated AUC/recall, and emits a **recommendation report** —
   proposed weights are never auto-applied to live corridor configs. A
   `--positives-source db` smoke test (n=4) confirmed the pipeline end-to-end;
   a full run (all corridor events as positives) is the current calibration
   pass in progress, see `docs/landslide_corridor_architecture.md` §19 for
   results once complete.
5. **Validation** — the calibration script's held-out folds give this
   codebase its first real AUC estimate. `backtest.py`'s recall-only metric
   is now a real check against all 14 of the corridor's historical events
   (not 5) — real result: 9/14 (64.3%) flag elevated-or-above, with the 5
   misses root-caused (3 to real near-zero measured InSAR deformation now
   correctly participating in the weighted score at its 0.15 weight, 2 to
   genuinely low-signal pre-Sentinel-1 events) rather than left as an
   unexplained number — see `docs/landslide_corridor_architecture.md` §19.

## Summary of Key Findings

- **Terrain factors** (slope, curvature, ruggedness) are universally
  validated. Use high-resolution DEM where possible; consider multi-scale
  derivatives.
- **Rainfall metrics**: include short-term (7d) and climatological anomaly.
  Rainfall anomaly is especially informative; dynamic thresholding could
  further refine weighting.
- **Soil moisture** should be integrated — remote sensing (AMSR, SMAP)
  strongly correlates with stability; gridded/model soil moisture is a valid
  substitute for gauge data.
- **Vegetation/bare-soil indices**: NDVI loss and BSI have proven value for
  detecting slides; update continuously from satellite imagery.
- **Drainage density**: include as-is — high-runoff areas carry elevated
  risk.
- **InSAR**: include latest deformation rate; uniquely detects slow-moving
  slides and should weight heavily where significant motion is observed.
- **Freeze–thaw**: cycle counts are valuable in cold regions; permafrost and
  freeze–thaw literature supports inclusion.
- **Seismic factors**: incorporate earthquake activity (recent PGA/seismicity
  density) and distance to faults — strong empirical fault-proximity
  correlations exist.
- **Historical slides**: use as a prior; slides recur in the same areas, so
  past density is predictive.
- **Topographic Wetness Index**: proxies soil-moisture accumulation from
  terrain alone; cheap to add since it's derived from data already fetched
  (DEM-based flow accumulation), ranked a top factor in cited ML studies.
- **Deforestation history**: multi-temporal land-cover/tree-cover-loss data
  captures a real, literature-quantified risk increase (~16% over a 5–7yr
  post-deforestation window) that a single-vintage land-cover snapshot
  cannot.
- **Lithology**: weak/clay rock types carry higher slide rates; usable only
  if a source finer than GLiM's 0.5° grid has real coverage for this region —
  unverified, requires a spike before committing to a fallback-free
  implementation.
- **Road proximity**: an anthropogenic factor (cut-slope disturbance) with
  real discriminative power for regional training points, though near-constant
  for corridor segments themselves since every segment is centered on the
  road.

**Overall recommendation:** refine scoring by tuning weights (ML or AHP/FR),
test against landslide inventories, and explore ensembling the analytic index
with a trained RF or similar model. Ensure each factor's scale and
distribution are appropriate to improve stability. For this codebase
specifically: calibrate via L2-logistic regression on a regional training
set (see "Additional Research" above) rather than a full ML model swap, to
preserve the transparent per-factor weighted-sum design and keep results
auditable against the existing hand-set weights.

## Sources

Peer-reviewed studies and authoritative reports cited above (author/year as
noted inline): Lee et al. (2014); Ma et al. (2024); Caleca et al. (2024); Ray
et al. (2010); Li & Duan (2024); Ding et al. (2025); Guo et al. (2024); Lu et
al. (2025); Xingfu et al. (2025); Wang et al. (2026); PNSN (Pacific Northwest
Seismic Network) educational materials; USGS landslide handbook guidance;
Ethiopian Gidabo and Sikkim AHP case studies. Additional sources from the
2026-07 follow-up batch: Beven & Kirkby (1979) (TWI origin); Hansen et al.
(2013) (Global Forest Change); Beck et al. (2019) (MSWEP); studies behind the
"Table 1" comparisons (deforestation risk %, land-use accuracy gain, road/
lithology susceptibility correlations) — citation numbers referenced only as
`[6]`/`[10]`/`[20]`/etc. in the source material without full bibliographic
detail. Full citations/DOIs were not provided in the source material and
should be attached when available.
