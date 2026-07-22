# Thakot–Dasu KKH Landslide Digital Twin — System Briefing

*Scope: the landslide hazard engine and its 3D runout simulator for the
Thakot–Dasu (Roghly) Karakoram Highway corridor, Kohistan, KP. GLOF is a
separate subsystem and is deliberately left out of this document.*

---

## 1. What the system is, and why it is a "digital twin"

The platform is a live, physics-and-data twin of a ~90 km stretch of the
Karakoram Highway, split into ~104 one-kilometre monitored segments (each a
1200 m-buffered slope polygon, because the road itself is rarely the failure
surface — the adjacent slopes are). For every segment it continuously ingests
real earth-observation feeds, scores landslide hazard from 20 physically
meaningful factors, and — on demand — runs a mass-conserving 3D landslide
runout simulation on the real terrain.

It earns the "twin" label in three concrete ways rather than as a slogan:

- **Real data, never fabricated.** Every factor is computed from a real
  source (satellite, reanalysis, catalog). Where a value cannot be computed it
  is stored as `null` ("unavailable ≠ 0"), and the scoring engine normalizes
  by *available* weight rather than silently treating a gap as zero hazard.
- **Emergent, mass-conserving physics.** The 3D simulator does not inject a
  scripted animation. A slope failure excavates a real scar from the DEM, the
  released mass is conserved cell-to-cell as it flows, entrains material, and
  deposits — discharge, runout distance and reach are *emergent* outputs, not
  prescribed inputs.
- **Best data actually on disk.** Terrain uses NASA High Mountain Asia **8 m**
  stereo DEM mosaics (cross-validated against Copernicus GLO-30, voids filled
  from GLO-30), not a coarser global product, wherever 8 m coverage exists.

---

## 2. The 20 hazard factors: data source, and why each is in the model

All thresholds/weights live in `config/corridors/thakot_dasu_kkh.yaml`.
Weights below are the **live, calibrated `kkh172patch4` weights**
(applied 2026-07-19). Citations are from the project literature review
(`docs/research/landslide_hazard_factors_literature_review.md`).

| Factor | Live weight | Data source | Why it's in the model (citation) |
|---|---|---|---|
| `rainfall_7d` (7-day total) | **0.212** | Open-Meteo Archive (ERA5-Land-derived) | Heavy rain is the most common trigger; 7-day accumulation balances antecedent wetness vs. delay. Picked **#1 factor by every ML model**. |
| `toe_erosion_proxy` | **0.201** | OSM river network + slope (nearest-channel distance) | River undercutting of the slope toe is a documented trigger (USGS landslide handbook). Strongest standalone factor after rainfall (CV AUC 0.787). |
| `historical_landslide_density` | **0.168** | NASA COOLR inventory (count within 5 km, strict temporal cutoff — no look-ahead leakage) | "Slides recur where slides happened before" (PNSN). Picked **#2 by every ML model**. |
| `distance_to_fault_km` | **0.149** | GEM Global Active Faults DB | Ding et al. (2025): 86.8% of slides within 300 m of a fault. Inverted (closer = riskier). |
| `monthly_rainfall_anomaly` | 0.116 | Open-Meteo vs. 10-yr climatology | Caleca et al. (2024): rainfall anomaly was the single most important predictor under extreme events. |
| `drainage_density` | 0.088 | DEM/OSM channel network in bbox | High drainage → fast runoff → pore-pressure rise; found the top trigger in a Himalayan case study. |
| `soil_moisture` | 0.052 | SMAP 9 km; **ERA5-Land fallback** pre-2015 | Ray et al. (2010): "as soil moisture increases, slope stability decreases." |
| `slope_stability_factor` | 0.052 | Infinite-slope Factor of Safety (see §3) | Physically-grounded FS; recurs in nearly every top ML feature set. |
| `seismic_activity` | 0.039 | USGS FDSN catalog (mag/distance/time-decayed, 30-day) | Strong shaking greatly raises slide likelihood (PNSN). |
| `vegetation_loss` | 0.028 | Sentinel-2 NDVI change | Root reinforcement loss; NDVI drop coincides with mapped slides. |
| `freeze_thaw_frequency` (now active-layer thaw depth, m) | 0.023 | ERA5 + SoilGrids → Stefan eqn (see §3) | Guo et al. (2024): freeze–thaw weakens soil structure — dominant in alpine/permafrost zones. Added after two Feb/Mar segment-065 slides that *no rainfall/seismic factor could explain*. |
| `slope` | 0.017 | Copernicus GLO-30 / HMA 8 m DEM | Almost always the top terrain predictor (Lee et al. 2014) — but see §2.1. |
| `lithology_susceptibility` | 0.015 | GLiM (disclosed coarse ~50 km grid) | Weak/clay rock types slide more; OneGeology has no real Pakistan WMS coverage. |
| `twi` (Topographic Wetness Index) | 0.014 | Derived from DEM flow accumulation (free) | Beven & Kirkby (1979); proxies soil-moisture accumulation from terrain alone. |
| `curvature` | 0.010 | DEM | Concave (water-accumulating) slopes riskier; inverted threshold. |
| `bare_soil_index` | 0.010 | Sentinel-2 BSI | Distinguishes fresh bare slide scars from vegetation (Ariza et al.). |
| `deforestation_history` | 0.005 | Hansen Global Forest Change (10-yr loss) | Deforestation raises slide risk ~16% over a 5–7 yr window. |
| `terrain_roughness` | 0.0* | DEM (TRI) | Collinear with slope/relief (see §2.1). |
| `relative_relief` | 0.0* | DEM | Same collinearity cluster. |
| `insar_deformation` | 0.0* | ASF HyP3 GAMMA InSAR (Sentinel-1) | Detects slow creep (Ma et al. 2024), but only ~20% real coverage here and most readings near-zero — zeroed honestly, not by conviction. |
| `road_proximity_km` | 0.0** | OSM roads | **Excluded from fitting** — near-total positive/negative separation traced to sampling bias (COOLR reports cluster near roads), not clean hazard signal. |

\* Near-zero from confirmed multicollinearity / thin real availability, **not**
a calibration error (reconfirmed on refit). \*\* Deliberately excluded.

### 2.1 Why "slope" carries so little weight (a real finding, not a bug)

The Karakoram corridor is *uniformly* steep — positive-event median slope
33.2° vs. non-event 34.8°. With no flat control ground in-sample, raw slope
angle can't discriminate who slides from who doesn't *here*. Additionally the
five terrain-shape factors (slope, curvature, roughness, relief, TWI) are
severely collinear (slope vs. TWI r = −0.916). As a block they carry ~6–9% of
weight; trusting any one individually would be misleading. A genuinely flat
point elsewhere would still correctly score low.

---

## 3. Filling data gaps by physics, not by guessing

Some quantities that matter physically have **no direct satellite product**.
Rather than drop them, the system derives them from data it *does* have,
through published formulas. The active-layer example
(`thaw_depth.py`, `hydrology_analysis/core.py`):

1. **Temperature → thawing index.** Fetch ERA5 daily mean temperature for the
   90-day antecedent window (batched monthly to respect CDS request limits);
   sum positive-degree days → thawing index `I` (degree-days).
2. **Soil texture → thermal properties.** Fetch SoilGrids clay/sand/silt/bulk
   density per point; compute thawed thermal conductivity `k_t` as a
   *geometric* texture-weighted mean of end-members (Johansen 1975 / Farouki
   1981 — geometric because heat conducts through series/parallel pathways).
3. **Stefan equation → active-layer thaw depth.**
   `z = √(2·k_t·I / (L·ρ_dry·w))`, the standard first-order thaw-depth
   estimate, with a **critical unit conversion** (`I` in degree-*seconds*, not
   degree-days — get this wrong and the answer is silently ~294× off).
4. **Thaw depth → slope stability.** Feed `z` as the failure-plane depth (the
   permafrost table acts as an impermeable sliding plane) into the
   **infinite-slope Factor of Safety** (Skempton & DeLory 1957 / SHALSTAB /
   SINMAP form): `FS = [c' + (γ − m·γ_w)·z·cos²β·tanφ'] / [γ·z·sinβ·cosβ]`,
   using real per-point SoilGrids friction angle/cohesion. FS < 1 = already
   failing; FS > ~1.5 = engineering "stable."

Every derived value carries a **provenance label** (e.g. `real_smap` vs
`modeled_proxy_default_scale`) so the twin never hides that a number was
modeled rather than measured. A first prototype using *fixed* soil constants
scored AUC 0.512 (chance) — the per-point real texture is what makes it work.

Soil moisture pre-2015 (before SMAP launched) is likewise back-filled from
ERA5-Land reanalysis (coarser, disclosed) so every historical event is scorable.

---

## 4. The ML story: L2 logistic vs. Random Forest vs. Gradient Boosting

### The dataset
- **Positives:** 77 real NASA COOLR landslide reports in a regional bbox.
- **Negatives:** 80 generated pseudo-absence points (random background, ≥1 km
  from any positive, dates drawn from the positive date range so factors don't
  separate by season). This is **not a confirmed-negative inventory** — a
  disclosed caveat on every result.
- 157 points × 20 factors, **5-fold spatially-blocked cross-validation**
  (20 km grid) so spatially-autocorrelated neighbours can't leak across
  train/test.

### The search — 2000+ combinations, per model
We did **not** hand-pick a feature set. `feature_combination_search.py`
exhaustively evaluated **all 2,048 combinations** of an 11-factor optional
pool (on a fixed 6-factor base) **across all three models = 6,144 (model,
combination) pairs**, none approximated. Re-run three times (v1→v3) as data
fixes landed. A separate greedy forward-selection pass corroborated it.

### Findings

| Model | Best AUC | Best recall | "Coin-flip" (35–65) predictions |
|---|---|---|---|
| **L2 Logistic** (live) | 0.917 | 0.753 | **27–33%** (never breaks out) |
| Random Forest | **0.950** | 0.871 | 24–26% |
| Gradient Boosting | 0.947 | 0.870 | **7–9%** |

- `rainfall_7d` and `historical_landslide_density` are picked **1st and 2nd by
  all three models independently** — the single most robust finding.
- `slope_stability_factor` (our physics factor) appears in nearly every top-5
  set across all models and criteria — real signal, not noise.
- `soil_moisture` and `insar_deformation` never drive a best set even at 100%
  availability — genuinely weak *for this corridor*, not a data artifact.

### Why we kept L2 logistic for the live alert
1. **Auditability at small n.** A linear weight vector gives a direct,
   per-factor `RiskFactorContribution` breakdown a human can defend to NDMA;
   a tree ensemble needs added SHAP machinery to explain a single call.
2. **The accuracy gain isn't trustworthy at n=157.** With ~31-point CV test
   folds, GB/RF's edge sits inside real sampling uncertainty.
3. **Directly comparable to the hand-set priors** it replaced.
   L2 (patch4) is live at **AUC 0.921, recall 0.753**.

### Why the best GB "felt like overfitting"
GB's headline number was seductive — only 7–9% ambiguous predictions vs. L2's
persistent ~30%. But probing the frozen model showed *why* it was so
confident, and it wasn't reassuring:
- GB's confidence comes from **`predict_proba` pinned near 0/1** — a narrow
  transition band. On the corridor simulator this made the score a
  **knife-edge step function**: only ~6 distinct output levels over the whole
  0–200 mm rainfall range, and a **single ~2 mm rainfall step jumped the score
  25 pts (median), up to 52 pts worst-case**. A 20→21 mm change flipped 49→82.
- **Rainfall + toe-erosion alone = 51% of GB's importance**; it was leaning on
  one dominant feature and carrying *dead* features (InSAR importance 0.000).
- Smoothing it (depth-1 stumps) is possible but there's **no free lunch**:
  every gain in smoothness costs the very confidence that was its selling
  point (ambiguity 9%→14%). The low-ambiguity and the knife-edge are the *same
  property*.

We later **retrained the shadow GB into a gentler form** — **600 small trees,
each a depth-1 "stump" (a single yes/no split)** at learning-rate 0.02,
subsample 0.5 — so the score ramps instead of stepping: worst-case rainfall
sensitivity dropped **52 → 21.5 pts per 2 mm** and distinct output levels rose
**6 → 27**. But recall slipped **0.870 → 0.856** and ambiguity rose **9% →
14%**, confirming smoothness and confidence are the *same property* — there is
no free lunch, and even the smoothest acceptable version still jumps ~21 pts
per 2 mm.

Conclusion: GB's confidence was **brittle over-commitment on a small sample**,
not robust skill. It ships only as an **experimental "🤖 GB shadow model"
second opinion** on the debug panel — it **never** feeds the live `risk_level`
or any alert. The smooth, honest, auditable L2 score does the alerting.

---

## 5. What the system actually does, and how reliable it is

**Does:** ingests real feeds on fixed cadences → recomputes each segment's
20-factor L2 hazard score and `risk_level` (low/moderate/elevated/high/
critical) → draws per-pixel susceptibility rasters and highly-susceptible
footprint polygons → on demand, runs a 3D mass-conserving runout of any
segment's scenario and reports volume, path, runout distance, reach (H/L),
and building damage.

**Reliability, stated honestly:**
- Live L2 model: **AUC 0.921, recall 0.753** (spatially-blocked CV, no
  leakage). Historical backtest: **9/14 events flag elevated-or-above**, with
  all 5 misses root-caused (3 = real near-zero InSAR at its old 0.15 weight, 2
  = genuinely low-signal pre-Sentinel-1 events), not left unexplained.
- Weights are **calibrated recommendations that a human deliberately applied**
  — nothing auto-updates the live config.
- Known limits are disclosed, not hidden: pseudo-absence negatives aren't
  verified-stable ground; InSAR coverage is ~20% (Sentinel-1 only from
  2014-10); lithology is a coarse ~50 km grid; small-n CV uncertainty is real.

---

## 6. Update frequency (per corridor config)

| Feed | Cadence |
|---|---|
| USGS earthquakes | every **15 min** (150 km radius, M≥3.0) |
| Open-Meteo rainfall | every **1 hour** |
| Sentinel-1/-2 (STAC) | poll every **6 hours** (≤40% cloud) |
| ERA5 / SMAP / SoilGrids / Hansen / GLiM | on-demand per scoring pass, disk-cached |
| Live thaw-depth / soil-moisture | recomputed on each hazard recalc |

---

## 7. The "highly susceptible" polygons

Two distinct products, deliberately **not** unified:

- **Static per-pixel susceptibility raster** (`corridor.html` overlay) is
  **terrain-only** on a globally-consistent 0–100 scale, at true **8 m HMA**
  resolution. Terrain-only because the four per-pixel terrain factors are only
  ~3.4% of the full model weight — the full formula would render each whole
  segment one near-uniform colour. Terrain-only lets steep/concave/wet cells
  read as discrete per-pixel red "strikes."
- **What-if hotspot polygons** (Simulate mode) use the *full* formula so
  rainfall/seismic sliders actually grow the slide-prone footprint live
  (`POST …/susceptibility-sim`, 8 m, debounced 250 ms). To avoid a "whole
  segment turns purple" flood when rainfall lifts the uniform baseline past the
  cutoff, the footprint is capped to each segment's worst ~5% (p95) sub-area —
  the real terrain-located initiation zone, stable across rainfall.

---

## 8. Terrain3D — how the 3D simulator works and how physics is kept honest

`viewer/terrain3d.html` + `terrain3d.js` (Three.js), backend
`api/routes/terrain.py`.

- **Terrain:** NASA HMA 8 m DEM mosaics (cross-validated vs. GLO-30, blunders
  >150 m replaced, stereo voids water-filled from GLO-30, median despiked),
  served as a Float32 heightmap. Sim grid runs 1:1 with the render grid (512)
  so flow follows the imagery's real drainage lines. Real GlobalBuildingAtlas
  LoD1 buildings are extruded on top.
- **Failure release:** a segment's susceptibility footprint is rasterized onto
  the sim grid; **each contiguous patch releases independently from rest** (so
  scattered slivers don't launch a single blob across the valley), volume from
  **Larsen (2010) `V = ε·Aᵞ`** on the real per-pixel area — real small slides
  (~800 m³) up to large ones, no artificial floor.
- **Runout physics (mass-conserving):** a staggered-grid local-inertial solver
  (signed face fluxes carry momentum) + upwind convective term (essential —
  without it surges stall at slope breaks) + **Voellmy–Salm rheology**
  (μ_eff = (1−r_u)·tanφ, saturation-dependent), curvature normal-stress factor,
  earth-pressure coefficients, **McDougall–Hungr entrainment** (capped), and a
  **Scheidegger volume–μ ceiling** per release, under a CFL sub-step guard.
- **Emergent, verified:** on a synthetic 30° ramp reach H/L = 0.47–0.55
  (Scheidegger mean 0.55–0.61); water ≈ Manning n 0.05. Rain-triggered
  failures auto-switch to a mobile debris-flow rheology (r_u rises with
  saturation → μ_eff drops), so they channelize down-valley instead of
  climbing the far bank. **Volume is conserved** across the 8 m→sim-grid
  resample (browser-verified: released volume = deposited volume).
- The terrain mesh visibly deforms (scar excavation darkens exposed earth);
  buildings collapse with per-vertex damage classes from peak intensity
  `I = depth·v²` (Jakob-style thresholds).

---

## 9. What to emphasise in the presentation

1. **"Real data or an honest `null` — never a fabricated number."** The
   provenance labels and disclosed caveats are the credibility story.
2. **Physics fills the gaps** — temperature → Stefan thaw depth → infinite-slope
   FS is the flagship example of deriving the unmeasurable from the measured.
3. **We tested 6,144 model/feature combinations and chose the *auditable*
   model on purpose.** GB was more confident *and* we could show that
   confidence was brittle overfitting — keeping L2 is a defensible research
   decision, not a limitation.
4. **Mass-conserving 3D runout** — volume in equals volume out; runout, reach
   and damage are emergent, matching published mobility ratios.
5. **Calibrated, not hand-waved:** AUC 0.921 with spatially-blocked CV and no
   leakage, with the backtest misses root-caused rather than hidden.
</content>
</invoke>
