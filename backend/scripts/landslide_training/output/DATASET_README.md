# KKH regional landslide-hazard training dataset

This is the training set used to calibrate the `thakot_dasu_kkh` corridor's
landslide-hazard factor weights (`landslide_hazard_weights` in
`config/corridors/thakot_dasu_kkh.yaml`). It is written for someone who did
not build this pipeline: what the data is, where every number came from,
what's real vs. synthetic, what's missing and why, and where the expensive
raw/intermediate data that backs it actually lives on disk.

**Calibration reports are not auto-applied by the scripts that produce
them** (see `NOT_AUTO_APPLIED_BANNER` in `report.py`) -- but
`kkh172patch3`'s proposed weights *have* been applied to
`config/corridors/thakot_dasu_kkh.yaml`'s `landslide_hazard_weights`, as an
explicit, deliberate human decision on 2026-07-18, then reloaded live via
`POST /admin/corridors/reload`. That's a one-time human action this
document records, not something any script did automatically.

## Which file is canonical

| run_id | rows file | status |
|---|---|---|
| `kkh172v1` | `kkh172v1_rows.json` | Original full 20-factor extraction. `insar_deformation` deliberately left `null` for every point (see below) and `freeze_thaw_frequency` used the old surface freeze-thaw-cycle-count model, not the current active-layer thaw-depth model. Superseded. |
| `kkh172patch1` | `kkh172patch1_rows.json` | Patches `kkh172v1` with the new thaw-depth model + a first pass of InSAR extraction, run before all 29 real HyP3 jobs had finished processing (14/157 points got a real `insar_deformation`). Superseded. |
| `kkh172patch2` | `kkh172patch2_rows.json` | Re-ran the InSAR extraction now that all 29 HyP3 jobs are `processed`, against the full 157-point set: `insar_deformation` availability rose from 14/157 (patch1) to 31/157 (19.7%). CV metrics (20 factors): AUC 0.909 (std 0.055), recall 0.829, n=157 (77 pos / 80 neg). Superseded by `kkh172patch3` below. |
| `kkh172patch2_rows_slope_stability.json` | same 157 points as `kkh172patch2` | Adds the real `slope_stability_factor` column (see "Reading the calibration results" below) via `add_slope_stability_factor.py`, reusing `kkh172patch2`'s already-provisioned AOIs/cached SoilGrids texture rather than a fresh extraction. Not itself a distinct "run" -- feeds directly into `kkh172patch3`. |
| `kkh172patch3` | *(same rows as above; this run_id only names the report, not a new rows file)* | **Canonical, applied live 2026-07-18.** 21 factors (`slope_stability_factor` added), `road_proximity_km` excluded from fitting. CV metrics: AUC 0.896 (std 0.035), recall 0.716. See `kkh172patch3.md` for the full report and "Reading the calibration results" below for why several weights moved sharply. |

Each `{run_id}_rows.json` is a flat JSON array, one object per training
point, all 21 live hazard-engine factor names plus identity fields (20
original + `slope_stability_factor`, added in `kkh172patch3` -- see
"Reading the calibration results"). Missing values are real JSON `null`,
never a silent 0 or fabricated value (matches the live engine's own
`compute_risk_score` "unavailable != 0" philosophy) -- see "Missing data"
below for how a model-fitting run is expected to handle them.

Each run also has a calibration report: `{run_id}.json` / `{run_id}.md` --
cross-validated AUC/recall, per-factor availability %, and current vs.
proposed weights. Read the `.md` first; it's the human-readable version of
the same `.json` payload `report.py` writes.

`{run_id}_provenance.json` (built by `build_provenance_manifest.py`, see
below) is the point-by-point traceability layer: for each point, which raw
on-disk folder/file backs its DEM/terrain factors and which real InSAR
product (if any) backs its `insar_deformation` value.

## Reading the `kkh172patch2` calibration results

The raw `proposed_weights` column in `kkh172patch2.md` is a mechanical
output (`|coefficient| / sum(|coefficients|) * current_total_weight`) --
it does **not** discount for how much real data backed each coefficient.
Two things worth deliberate human judgment before touching
`landslide_hazard_weights`, not blind adoption of the table:

1. **`insar_deformation` proposes `0.000`, down from a current `0.150`
   (tied for the single largest weight in the live config).** Availability
   is now 31/157 (19.7%) -- real, but still thin, and the median of the
   *real* (non-imputed) observations normalizes to ~0, i.e. most real
   deformation readings in this sample are near-zero regardless of label.
   That could mean (a) genuinely weak signal at this timescale/resolution
   for most of these events, or (b) the specific ~24-day interferogram
   pair available for a given event just didn't happen to bracket whatever
   window actually showed pre-failure acceleration. A hard cut to 0 given
   only 20% real coverage is a strong claim from a thin sample -- consider
   a partial reduction while continued backfill raises availability,
   rather than zeroing a factor the broader literature treats as
   physically meaningful.
2. **`road_proximity_km` (0.020 -> 0.188, ~9x) and
   `historical_landslide_density` (0.020 -> 0.169, ~8.5x) both jump
   sharply, and both are 100% available -- not a data-thinness artifact.**
   But COOLR positives are real *reported* events, and reporting is
   plausibly denser near roads/settlements (where someone notices and
   files a report) than in the wider bbox generated negatives are drawn
   from uniformly, including remote roadless terrain. The model may be
   partly learning "was this near where people report things," not purely
   physical hazard. Worth checking the positive/negative road-distance
   distributions directly before adopting a weight increase this large.
3. Factors with availability under ~25% (`vegetation_loss` 3.8%,
   `bare_soil_index` 5.1%, `soil_moisture` 22.9%) had their weights cut
   substantially too -- directionally plausible (their current weights
   were already modest) but treat the exact proposed magnitude as
   low-confidence; a handful of real points is driving each coefficient.
4. `terrain_roughness`/`relative_relief` collapsing toward 0 despite 100%
   availability is a different kind of result -- likely redundant with
   `slope`/`curvature`/`twi` once all are in the same fit
   (multicollinearity), not "these don't matter physically."

None of this is a reason to distrust the pipeline -- AUC 0.909 (std 0.055)
across 5 spatially-blocked folds is a solid, genuine result on real,
non-fabricated data. It's a reason to read `availability_pct` next to every
proposed weight before applying it, exactly as `report.py`'s banner already
insists.

### Decision: `road_proximity_km` excluded, see `kkh172patch2_excl_road`

Checked directly (not just theorized): positive vs. negative
`road_proximity_km` distributions barely overlap (median positive 152m from
a road, median negative 2.28km; only 8/80 negatives closer than the median
positive) -- consistent with the negative-sampling design (uniform across a
75km-buffered bbox, mostly remote roadless terrain) rather than a clean
graded hazard signal, since positives (real COOLR reports) are concentrated
near accessible infrastructure by how they get documented in the first
place. A road-distance-matched negative-sampling fix was implemented
(`sampling.py`'s `generate_negative_samples_road_matched`, available via
`train_landslide_weights.py --negative-sampling road_matched`, now the
script's default) but requires a full multi-hour re-extraction to actually
use (all 20 factors refetched for a new negative set) -- deferred; not run
for this calibration.

Given that, the factor was excluded from fitting entirely rather than
trusting its confounded coefficient -- `fit_model.run_training`'s new
`exclude_factors` parameter, `report.py`'s `excluded_factors` disclosure.
Result: **`kkh172patch2_excl_road`** (same underlying data as
`kkh172patch2`, different fitting decision) -- AUC 0.887 (std 0.035),
recall 0.664 (down from 0.909 / 0.829 with the factor included). That
recall drop is real and worth sitting with: in this specific
cross-validated sample, `road_proximity_km` was carrying discriminative
power the other 19 factors don't replace. Some of that could be genuine
(road-cut destabilization is a documented real landslide trigger
mechanism), some could be the same sampling confound doing work on the
held-out fold too -- this dataset can't currently tell those apart, which
is exactly why excluding rather than trusting the weight was the safer
call absent the road-matched re-extraction.

Most of the freed weight lands on `historical_landslide_density` (0.020 ->
0.224, ~11x) and `distance_to_fault_km` (0.040 -> 0.185, ~4.6x). Worth one
more honest caveat: `historical_landslide_density` is built from the same
COOLR reported-events inventory as the positives themselves (see the data
dictionary above -- independent inventory, strict temporal cutoff, no
label leakage in the ML sense) but that inventory likely inherits *some*
of the same reporting-density-near-infrastructure pattern as
`road_proximity_km`, just less starkly (real geological clustering of
repeat failures is also a well-documented phenomenon, unlike raw road
proximity). Not flagged as confounded enough to exclude, but not assumed
clean either.

### Finding: `slope`'s low weight is real, and has two distinct causes

Checked directly, not assumed: positive vs. negative `slope` distributions
are nearly identical in this sample (median positive 33.16 deg, median
negative 34.75 deg) -- unlike `road_proximity_km`, this isn't a sampling
artifact. The Karakoram corridor is uniformly steep; there's no flat
control group, so raw slope angle alone doesn't discriminate who slides
from who doesn't *in this sample*. A genuinely flat point elsewhere would
still correctly score low -- but a coefficient fit on a narrow, uniformly-
steep sample shouldn't be trusted to generalize slope's importance to
flatter terrain if any exists in the wider network.

Separately, and compounding it: `slope`, `curvature`, `terrain_roughness`,
`relative_relief`, and `twi` are severely collinear -- `slope` vs `twi`
r=-0.916 (TWI is mathematically derived from slope, so this isn't
coincidence), `terrain_roughness` vs `relative_relief` r=0.973. Forcing a
sparse fit (L1/Lasso instead of the standard L2) still zeroed `slope`
entirely and put weight on `terrain_roughness`/`relative_relief` instead --
confirming slope really is the weakest discriminator in that correlated
cluster, not signal hidden by dilution. As a block, the five terrain-shape
factors carry ~6.6% (L2) to ~9.4% (L1) of total weight either way -- a more
stable way to think about "how much terrain shape matters" than trusting
any one of the five individually.

### Addition: `slope_stability_factor` (real infinite-slope factor of safety)

Implemented for real, not just discussed: `hydrology_analysis/core.py` gained
`effective_friction_angle_deg`/`effective_cohesion_kpa`/
`infinite_slope_factor_of_safety` (standard infinite-slope stability model,
disclosed literature end-members), wired into
`backtest._historical_slope_stability_factor`, which combines real slope +
active-layer thaw depth (as the failure-plane depth -- the same permafrost-
table-as-sliding-plane physical basis `_historical_thaw_depth` already
uses) + moisture + real per-point SoilGrids texture where available (not
one fixed constant for every point -- a first prototype using fixed
constants for the whole sample scored AUC 0.512, barely above chance,
specifically because it couldn't express real point-to-point geological
variation).

Computed for 138/157 points (88%) via `add_slope_stability_factor.py`,
reusing `kkh172patch2`'s already-provisioned AOIs and already-cached
SoilProperties (0 new SoilGrids cost for the 144/157 points already
fetched; a real, rate-limited fetch only for the rest) rather than forcing
a fresh multi-hour extraction.

Standalone, it's still weak (AUC 0.530 with real per-point texture --
better than the fixed-constant prototype's 0.512, but not by much; median
FS for positives 1.41 vs. negatives 1.44, nearly identical). Same root
cause as raw slope: this dataset's pseudo-absence negatives are "not yet
observed to fail," not verified-stable ground, which caps any purely
static terrain/geotechnical predictor here. But unlike `road_proximity_km`,
it's only moderately correlated with existing factors (r=-0.405 with
`freeze_thaw_frequency`, r=-0.065 with `slope` -- not the near-1.0
confound signature), and it measurably improves the full model when
included: AUC 0.887 -> 0.896, recall 0.664 -> 0.716, versus the
road-excluded/no-stability-factor baseline.

**Not yet computed by the live scoring engine.**
`landslide_hazard_engine/service.py`'s `gather_factors()` builds its
`FactorInput` list from a hardcoded set of factor names it knows how to
compute per real segment, and `slope_stability_factor` isn't in it yet --
so its weight is currently inert for live scoring (never included in
`compute_risk_score`'s `factors` list at all, not defaulted to anything
wrong). Wiring it in for real segments needs per-segment SoilGrids texture
(not yet fetched for segments the way it is for training points) and a
`service.py` change -- a real, separate follow-up.

### Applied: `kkh172patch3`, superseded by `kkh172patch4`

`kkh172patch3`: `road_proximity_km` excluded (as above), `slope_stability_
factor` added at its fitted weight (0.076). Result: AUC 0.896 (std 0.035),
recall 0.716, n=157. Applied to `config/corridors/thakot_dasu_kkh.yaml`'s
`landslide_hazard_weights` and reloaded live on 2026-07-18 -- see
`kkh172patch3.md` for the full per-factor table.

**`kkh172patch4` (2026-07-19) supersedes it** -- same 157-point dataset,
same `road_proximity_km` exclusion, refit after three real fixes landed
that patch3 predates: `toe_erosion_proxy`'s river-ingestion timing bug (0%
available at patch3 time, hence its 0.0 weight then), `soil_moisture`'s
ERA5-Land fallback (23% -> 100% availability), and `slope_stability_
factor` going from calibration-only to actually live-wired in `gather_
factors()` (found and fixed as a direct side effect of building the shadow
score -- see below). Result: **AUC 0.921 (std 0.039), recall 0.753** --
both improved over patch3, and `toe_erosion_proxy` goes from an inert
0.0 to **0.201, the second-highest weight after `rainfall_7d`** (0.212) --
exactly the "single strongest standalone factor" finding from the v3
combination search finally reflected in the live L2 score, not just the
offline exploration. `terrain_roughness`/`relative_relief`/`road_proximity_
km`/`insar_deformation` all stay at (or very near) 0.0 under the refit too
-- reconfirms those exclusions are real findings, not artifacts carried
over from patch3's stale data. **Applied to `config/corridors/thakot_
dasu_kkh.yaml` and reloaded live on 2026-07-19** (`/admin/corridors/reload`
+ a full recalc of all 104 segments, 0 failures) -- see `kkh172patch4.md`
for the full per-factor table. The weight total (1.20, not 1.0 --
`compute_risk_score` normalizes by *available* weight at score time, not a
fixed total, so the two totals matching just means nothing was silently
rescaled) is preserved exactly across all three configs (patch3, patch4).

### Fixed: live `freeze_thaw_frequency` was computing the wrong thing entirely

Found while scoping the ML-comparison work, not something introduced by
this calibration round. `config/corridors/thakot_dasu_kkh.yaml`'s
`freeze_thaw_frequency` threshold (`unit: active_layer_thaw_depth_m`,
0-3m) was already calibrated against the real Stefan-equation depth model
this dataset's `freeze_thaw_frequency` column measures -- but
`landslide_hazard_engine/service.py`'s live `gather_factors()`, until now,
still computed the *old* freeze-thaw **cycle-count** proxy (0-30ish real
ERA5 freeze-thaw days per month) for real corridor segments, silently
normalized against a threshold meant for meters of depth. A real segment
with as few as 3 freeze-thaw days in the last 30 already saturated this
factor to maximum hazard, regardless of anything physically real -- this
predates the `kkh172patch3` weight change (it was already wrong at the old
0.05 weight too, just less visible).

Fixed by moving `historical_thaw_depth` (renamed from
`backtest._historical_thaw_depth`) into its own module,
`landslide_hazard_engine/thaw_depth.py`, so `service.py` could import and
call it directly with `event_date=now` for live segments -- the same real
model, same real per-segment SoilGrids texture, just evaluated for the
present instead of a historical event. `backtest.py` keeps
`_historical_thaw_depth` as a plain alias for backward compatibility.

Before retiring the old cycle-count computation, tested empirically
whether it was worth *keeping alongside* the depth model as a second,
separate calibration factor (`freeze_thaw_cycle_count`) -- it wasn't:
Gradient Boosting scored bit-for-bit identical (AUC 0.939, recall 0.832)
with or without it on the 157-point set; L2 logistic showed a negligible,
within-noise change. Retired rather than kept as a second factor. No
refit or config change was needed for this fix -- the training data and
the already-applied weight were always correct; only live computation was
wrong.

### Investigated: Random Forest / Gradient Boosting vs. the L2-logistic approach

The literature review doc's stated reason for using L2-regularized
logistic regression over a full ML model swap (`docs/research/
landslide_hazard_factors_literature_review.md`) is auditability at small
n, explicitly flagging that "an accuracy gain [from RF/XGBoost] isn't
verified to materialize at this sample size." Tested directly rather than
left as an assumption: on the same 20 factors (`road_proximity_km`
excluded), same spatially-blocked 5-fold CV --

| model | AUC | recall | predictions in the 35-65 "coin-flip" band |
|---|---|---|---|
| L2 Logistic (current live approach) | 0.896 | 0.716 | 35% (55/157) |
| Random Forest (300 trees) | 0.928 | 0.768 | -- |
| Gradient Boosting | 0.939 | 0.832 | **11% (18/157)** |

The accuracy gain *does* materialize here, and the confidence-distribution
gap is the more striking part: over a third of L2's predictions land in an
ambiguous near-50 zone (not confidently hazardous or confidently safe),
vs. 11% for Gradient Boosting -- GB isn't just ranking slightly better, it
makes decisively more confident individual calls, which matters more than
AUC alone for anything a human has to act on. Not adopted as a live
replacement (see `report.py`'s auditability reasoning -- a tree ensemble
doesn't give the same direct per-factor `RiskFactorContribution` breakdown
without added SHAP machinery, and n=157 with ~31-point CV test folds means
some of this gap could still narrow under more rigorous hyperparameter
tuning). Being built as a parallel shadow score instead -- see below.

### Feature-selection search: which factors actually matter, and how many are needed

Greedy forward selection (start empty, repeatedly add whichever remaining
factor most improves mean CV AUC) across L2/Random Forest/Gradient
Boosting, over all 20 non-excluded factors plus `freeze_thaw_cycle_count`
tested as a candidate again here (per an explicit request to keep it in
the pool even though the full-set test above found no value from it) --
not a literal brute-force of every combination (computationally
infeasible at this factor count), but a principled O(n^2) search that
gives the same practical answer: an importance ranking and a real
performance-vs-size curve. See `feature_selection_search.py` and
`output/feature_selection_search.json` for the full per-step results.

**`rainfall_7d` and `historical_landslide_density` are picked 1st and 2nd
by all three models, independently** -- the single most robust finding in
this whole calibration effort. Everything after that diverges by model:

- **L2 Logistic never gets confident no matter how many factors it gets.**
  The ambiguous-prediction rate stays in a 34-41% band across the *entire*
  5-to-21-factor range -- adding more factors doesn't fix it. A real
  architectural ceiling for a linear-in-log-odds model on this data, not a
  missing-factor problem.
- **Random Forest peaks early (~3 factors, AUC 0.902, 12% ambiguous) and
  gets *less* confident as more factors are added** (36% ambiguous by the
  full 21-factor set) -- extra weak/redundant factors visibly dilute its
  splits.
- **Gradient Boosting is the strongest and most stable across sizes**,
  and shows a real tradeoff between two different optima: ~6-9 factors
  maximizes recall (0.897 at 6-8 factors), while ~16-17 factors minimizes
  the ambiguous rate (7-8%, its best confidence anywhere). No single "best"
  size -- which one matters depends on whether missing a real positive or
  issuing a low-confidence call is the bigger operational cost.
- **`freeze_thaw_cycle_count` *does* add real value -- context-dependent.**
  Picked 5th by Gradient Boosting in a compact feature set (AUC 0.925 ->
  0.929, recall 0.870 -> 0.884) -- contradicting the earlier full-21-factor
  test where adding it last showed zero effect. Its marginal contribution
  was real but got masked once enough other factors already covered the
  same ground. Confirms the value of testing at multiple sizes, not just
  the full set -- a factor's usefulness isn't a fixed property, it depends
  on what else is already in the model.
- **`freeze_thaw_frequency` (the raw depth value) is consistently one of
  the *least* useful standalone factors across all three models** --
  picked last or second-to-last every time. Its real predictive value
  seems to live almost entirely in its combination with slope
  (`slope_stability_factor`, picked 3rd by L2), not as an independent
  signal. Doesn't change that fixing its live computation was still
  correct (a factor being weak is not the same as a factor being wrong),
  but it's a real, disclosed limit on how much weight it should carry
  either way.

### Exhaustive combination search (v3): the definitive answer

The greedy search above is O(n^2) and only explores one path through
factor-space. To get a real answer -- not an approximation -- `feature_
combination_search.py` exhaustively tests **every one of the 2048
combinations** of an 11-factor optional pool on top of a fixed base (`toe_
erosion_proxy, rainfall_7d, historical_landslide_density, seismic_
activity, distance_to_fault_km` + a PCA-collapsed `dem_composite` standing
in for the 5 severely-collinear DEM factors), across all three models --
6144 (model, combination) pairs total, all evaluated, none approximated.
Run three times as the underlying data improved: v1 (before `toe_erosion_
proxy` and `soil_moisture` fixes), v2 (after `toe_erosion_proxy` patched
from 0% to 100% availability), **v3 (after `soil_moisture` also patched
from 23% to 100% availability via the ERA5 fallback -- see below)**. Full
results: `output/feature_combination_search_v3.jsonl`; reproduce via
`analyze_combination_search.py`.

**Gradient Boosting wins decisively on the metric that actually matters
for a deployed alert (confident, not-a-coin-flip predictions):**

| model | best set found | n | AUC | recall | ambiguous% |
|---|---|---|---|---|---|
| L2 Logistic | +drainage_density, lithology_susceptibility, monthly_rainfall_anomaly, slope_stability_factor | 10 | 0.917 | 0.753 | 33% |
| Random Forest | +drainage_density, freeze_thaw_frequency, monthly_rainfall_anomaly, slope_stability_factor, vegetation_loss | 11 | 0.950 | 0.871 | 24% |
| **Gradient Boosting** | +drainage_density, insar_deformation, monthly_rainfall_anomaly, slope_stability_factor, vegetation_loss | 11 | 0.947 | 0.870 | **9%** |
| Gradient Boosting (most compact) | +drainage_density, slope_stability_factor | 8 | 0.931 | 0.843 | **7%** |

RF matches or slightly beats GB's raw AUC (0.950 vs 0.947) but stays stuck
at 24-26% ambiguous even in its best sets -- it ranks well but still
hedges individual calls. L2 never breaks out of its 27-33% ambiguous band
here either, consistent with the earlier full-set/greedy-search finding
that this is an architectural ceiling for a linear-in-log-odds model, not
a missing-factor problem. GB is the only model where ~90% of predictions
land outside the 35-65 coin-flip zone.

**`slope_stability_factor` appears in nearly every top-5 row across all
three models and all three ranking criteria (AUC, recall, lowest
ambiguous%)** -- the single most consistent finding across the whole
combination search, and further confirmation (on top of the greedy
search's L2-picked-3rd result) that the infinite-slope physics factor
built earlier this session is real signal, not noise.
`monthly_rainfall_anomaly`, `drainage_density`, and `vegetation_loss` also
recur consistently in top sets. `soil_moisture` and `insar_deformation`
appear occasionally but never drive a best result, even now that `soil_
moisture` is at 100% availability -- its earlier low ranking wasn't an
availability artifact, it's genuinely a weak factor for this corridor.

Caveat: n=157 with 5-fold spatial CV means the 6-9% ambiguous figures on
the most compact sets (n=8) carry real sampling uncertainty at the
percentage-point level -- the *ranking* (GB > RF > L2, `slope_stability_
factor` matters, `soil_moisture`/`insar_deformation` don't) is the
trustworthy part, not the exact digits.

This is the factor set (`toe_erosion_proxy, rainfall_7d, historical_
landslide_density, seismic_activity, distance_to_fault_km, dem_composite,
drainage_density, insar_deformation, monthly_rainfall_anomaly, slope_
stability_factor, vegetation_loss` -- 11 total, GB's balanced-AUC/recall
pick) selected for the shadow Gradient Boosting score.

### Data-availability root causes: why BSI, toe-erosion, vegetation loss, and soil moisture were sparse

Two genuinely different root causes, easy to conflate:

- **Real satellite/sensor launch-date constraints (not fixable by any
  pipeline change).** SMAP (`soil_moisture`'s original real source)
  launched 2015-01-31 -- any training point predating that has zero real
  SMAP coverage, full stop. Sentinel-2 (source for `bare_soil_index` and
  `vegetation_loss`'s NDVI-based inputs) only becomes reliably available
  ~2017 once both satellites in the constellation were operational. On top
  of the hard launch-date floor, both have real secondary hit-rate limits
  even *after* launch: SMAP's ~9km orbital revisit leaves real gaps (~60%
  hit rate when a point is otherwise eligible), and Sentinel-2 optical
  imagery is unusable under cloud cover (~33% hit rate when eligible in
  this corridor's terrain).
- **Stale-cache/pipeline bugs (fixable, and the fixes were free wins).**
  `toe_erosion_proxy` was a different problem entirely: 0% availability
  wasn't a satellite constraint, it was that the training data snapshot
  predated river-network ingestion by 2 days, so every point's proxy
  computation ran against an empty river layer. Patched via `add_toe_
  erosion_proxy.py` reusing the now-ingested rivers -- went from an inert
  constant to the single strongest standalone factor found all session
  (AUC 0.787 CV standalone), and got promoted into the fixed base for the
  v2/v3 combination searches.

### `soil_moisture`: ERA5-Land reanalysis fallback closes the SMAP gap

Rather than accept `soil_moisture`'s 23% real-SMAP availability as a hard
floor, `add_era5_soil_moisture_fallback.py` extends `historical_thaw_
depth`'s existing `_historical_soil_moisture` to fall back to ERA5-Land
reanalysis (`volumetric_soil_water_layer_1`, 0-7cm depth) whenever real
SMAP coverage doesn't reach a point's date -- ERA5 reanalysis goes back to
1940, so it reaches every real COOLR event this dataset has ever trained
against. Coarser than SMAP (~31km grid vs ~9km) and model-derived rather
than a direct satellite retrieval -- a real, disclosed precision downgrade,
not a fabricated substitute. Each row's `soil_moisture_source` field
records which one was actually used (`real_smap` vs
`real_era5_reanalysis`). Result: `soil_moisture` availability went from
23% to **100%**, verified against the v3 combination search above -- and,
notably, its combination-search ranking *didn't* improve with full
availability, confirming its earlier low importance was a genuine weak-
signal finding, not an artifact of missing data.

### Shipped: the shadow Gradient Boosting score, live on every corridor segment

The GB "balanced" set from the v3 combination search (AUC=0.947,
recall=0.870, ambiguous%=9%; base 5 + `dem_composite` + `drainage_density,
insar_deformation, monthly_rainfall_anomaly, slope_stability_factor,
vegetation_loss`) is now a real, deployed second opinion, not just a
calibration-time finding:

- `scripts/landslide_training/train_shadow_gb_model.py` fits the final GB
  model on all 157 points (CV already validated the factor set; a further
  held-out split would only forfeit real signal at this n) and persists a
  self-contained artifact (`landslide_hazard_engine/shadow_model/
  gb_shadow_model.joblib` -- model + DEM-cluster PCA transform + imputation
  medians + the exact normalization thresholds used at training time, so a
  later change to the live corridor's calibrated thresholds can't silently
  change what this frozen model was actually validated against).
- `landslide_hazard_engine/shadow_model.py` loads it once per process and
  scores every live `recalc_landslide_hazard()` call, reusing the exact
  same factor values already gathered for the primary L2 score -- no
  second round of DB/raster/API calls. Returns `None` (not a fabricated
  score) whenever fewer than half the 11 features are real for a given
  segment.
- `risk_assessments.shadow_gb_score` (migration `0011`) stores it alongside
  `overall_score`; the `/aois/{code}/risk` API and the debug viewer's risk
  panel both surface it small, labeled experimental, never feeding
  `risk_level` or alerting.
- Live-verified on a real corridor segment: `overall_score=22.4` (L2) vs.
  `shadow_gb_score=16.3` (GB), 90% confidence -- same general direction,
  a real second read, not a contradictory one.

**Side effect found while wiring this up: `slope_stability_factor` had a
real calibrated weight (0.076, from `kkh172patch3`) sitting in the live
corridor config since earlier this session, but `gather_factors()` never
actually computed it for a live segment** -- the same class of bug as the
earlier `freeze_thaw_frequency` mismatch (a real weight budget pointing at
a factor slot nothing populated, silently inert rather than wrong). Fixed
in the same change: `_slope_stability_factor` in `service.py` now computes
it live from the segment's real slope and `_freeze_thaw_depth_m` depth,
reusing `historical_slope_stability_factor` (moved from `backtest.py` to
`thaw_depth.py`, the same circular-import-avoidance move already used for
`historical_thaw_depth`, aliased back for existing call sites). All corridor
segments' `config_snapshot` were refreshed (`reload_all_corridors`) to pick
up this and the earlier-applied `kkh172patch3` weights, which had been
edited into the corridor YAML but not yet re-synced to the already-
provisioned segment rows in the database.

## Sampling methodology

- **Positives** (`label=1`): real NASA COOLR ("Cooperative Open Online
  Landslide Repository") event reports within a bbox extending well beyond
  the corridor itself (see `sampling.py`'s `fetch_positive_samples`).
  `point_id` is `coolr_<event_id>`.
- **Negatives** (`label=0`): generated pseudo-absence points -- random
  background locations within the same bbox, rejected if within 1km of any
  known positive. Each negative's `reference_date` is drawn uniformly from
  the *observed positive date range*, not "today" -- otherwise
  rainfall/seismic/thaw factors would separate the two classes by season/
  recency rather than by real hazard signal (see `sampling.py`'s
  `generate_negative_samples` docstring). `point_id` is `neg_<index>`.
- This is **not a confirmed negative inventory** -- "nothing happened here"
  isn't independently verified, just "no COOLR report + far from a known
  positive." AUC/recall computed from it are a genuine signal but inherit
  whatever bias the pseudo-absence strategy has; see each report's own
  "Sample size caveat" section.

## Field-by-field data dictionary

`unit`/`low`/`high` are this corridor's real normalization thresholds from
`config/corridors/thakot_dasu_kkh.yaml`'s `landslide_hazard_thresholds` --
the same ones `glof_risk_engine.core.normalize` uses live, so a raw value
here maps to the identical [0,1] hazard-direction space the live engine and
`fit_model.py`'s logistic regression both use. Where `low > high`, the
factor is *inverted*: a smaller raw value is more hazardous (e.g. closer to
a fault = higher risk).

| field | unit | range | source / method |
|---|---|---|---|
| `point_id` | -- | -- | `coolr_<event_id>` (real COOLR) or `neg_<index>` (generated) |
| `label` | -- | 0/1 | 1 = real landslide event, 0 = generated pseudo-absence |
| `reference_date` | ISO8601 UTC | -- | real COOLR event date, or a date drawn uniformly from the positive date range (negatives) |
| `lat`, `lon` | degrees | EPSG:4326 | point location |
| `slope` | deg | 0-45 | Copernicus GLO-30 DEM, per-point terrain analysis |
| `curvature` | 1/m profile curvature | 0.01 to -0.01 (inverted: concave = riskier) | GLO-30 DEM terrain analysis |
| `terrain_roughness` | m (TRI) | 0-15 | GLO-30 DEM terrain analysis |
| `relative_relief` | m | 0-300 | GLO-30 DEM terrain analysis |
| `twi` | unitless | 3-12 | topographic wetness index, GLO-30 DEM terrain analysis |
| `rainfall_7d` | mm | 0-200 | Open-Meteo Archive API (ERA5-Land-derived), 7-day sum ending at `reference_date` |
| `monthly_rainfall_anomaly` | pct | -30 to 100 | Open-Meteo Archive API vs. monthly climatology |
| `soil_moisture` | m3/m3 | 0.05-0.45 | real SMAP reading nearest `reference_date`, else `null` (no proxy fallback at this factor slot) |
| `vegetation_loss` | mean NDVI change | 0 to -0.3 (inverted) | Sentinel-2 STAC, NDVI before vs. after `reference_date` |
| `bare_soil_index` | unitless (BSI) | -0.2 to 0.3 | Sentinel-2 STAC, same scene pair as `vegetation_loss` |
| `insar_deformation` | abs mm over observed baseline | 0-30 | real ASF HyP3 GAMMA InSAR (Sentinel-1), see "InSAR coverage" below -- `null` for ~all pre-2014-10-03 events (physically impossible) and most post-2014 events too (bounded backfill, not exhaustive) |
| `drainage_density` | km/km2 | 0-5 | corridor-agnostic hydrology analysis (OSM rivers within bbox) |
| `toe_erosion_proxy` | unitless | 0-1 | derived from nearest-river distance + slope (`hydrology_analysis.core.toe_erosion_proxy`) |
| `freeze_thaw_frequency` | active-layer thaw depth, **meters** (name is legacy) | 0-3 | simplified Stefan-equation physical model: 90-day antecedent ERA5 thawing index (degree-days) + SoilGrids texture/bulk density + soil moisture (real SMAP if available, else an antecedent-moisture proxy). See `backtest._historical_thaw_depth`. `_thaw_depth_source` field on each row discloses which real inputs were actually used. |
| `deforestation_history` | pct area lost within lookback | 0-40 | Hansen Global Forest Change, real per-point tile lookup |
| `lithology_susceptibility` | unitless | 0-1 | GLiM (Global Lithological Map) lookup table, real spatial join |
| `seismic_activity` | magnitude/distance-decayed score | 0-1 | USGS FDSN catalog, real historical range query, 30-day lookback before `reference_date` |
| `distance_to_fault_km` | km | 20-0 (inverted) | real GEM fault trace database, corridor-agnostic nearest-distance |
| `road_proximity_km` | km | 5-0 (inverted) | real OSM road features, corridor-agnostic nearest-distance |
| `historical_landslide_density` | nearest-segment event count | 0-3 | count of real COOLR events within 5km that occurred *strictly before* this point's own `reference_date` (temporal cutoff prevents look-ahead leakage) -- sourced from the full regional COOLR inventory, never this sample set's own labels (prevents label self-reference / leakage) |
| `slope_stability_factor` | factor of safety, unitless | 4.0-1.0 (inverted: FS=1.0 is the classic failure threshold) | real infinite-slope stability model combining `slope` + `freeze_thaw_frequency` (as failure-plane depth) + moisture + real per-point SoilGrids texture where available (disclosed defaults otherwise) -- see `hydrology_analysis.core.infinite_slope_factor_of_safety` and `backtest._historical_slope_stability_factor`. Added in `kkh172patch3`; calibration-only, not yet computed by the live scoring engine (see "Reading the calibration results") |
| `_thaw_depth_source` | -- | -- | disclosure field, not a factor: which real inputs backed `freeze_thaw_frequency` for this point (e.g. `historical_era5_cds_query+real_smap`) |
| `_slope_stability_source` | -- | -- | disclosure field, not a factor: which real inputs backed `slope_stability_factor` for this point (e.g. `real_soilgrids_texture+real_smap`, or `missing_slope_or_depth` when not computable) |

## Missing data: convention and handling

A `null` in these files is a **real absence**, never a fabricated
placeholder -- if a value couldn't be computed (no coherent InSAR pair, no
Sentinel-2 scene within the lookback window, hydrology analysis failed for
that point, etc.) the field is `null` and stays `null` in this dataset.

Imputation happens **downstream, at model-fit time only**
(`fit_model.py`'s `impute_missing`): per-factor median imputation, with the
pre-imputation availability % for every factor recorded in each run's
report (`availability_pct`). A factor imputed for most of the sample gets a
visibly low availability % right next to its proposed weight in the
report -- read that column before trusting a large weight swing on a
thin-availability factor. This dataset intentionally ships the *raw*
`null`s so a different fitting strategy (multiple imputation, a
missingness indicator, dropping a factor entirely) can be applied without
re-extraction.

## InSAR coverage: why it's inherently partial

- Sentinel-1 launched 2014-10-03. **93/157 points (59%) predate that date**
  -- `insar_deformation` is `null` for those not because of missing effort,
  but because no InSAR data can ever exist for them.
- Of the 64 points with a `reference_date` on or after Sentinel-1's launch,
  coverage is bounded by a deliberate, minimal backfill
  (`insar_training_backfill.py`): 29 real HyP3 jobs, computed via greedy
  temporal clustering (`compute_coverage_windows`) to cover those 64 dates
  with a minimal set of ~24-day windows, each submitted against the
  corridor's own bbox (not each point's individual location).
- A point only gets a real `insar_deformation` if **both** (a) its own
  small AOI genuinely spatially overlaps that job's actual raster extent
  (real `rasterio.mask`, not a bbox guess -- a job anchored to the
  corridor can miss a training point tens of km away even when the dates
  match), and (b) its `reference_date` falls within
  `INSAR_DATE_TOLERANCE_DAYS` (5 days) of the job's acquisition bracket.
- `{run_id}_provenance.json` records, for every point, either the real
  job that supplied its value, or (if spatially covered but temporally
  outside tolerance) which job came close and by how many days -- see
  next section.

## Point-by-point provenance and raw data locations

Run (from the `backend/` directory inside the container):

```
python scripts/landslide_training/build_provenance_manifest.py \
  --rows-path scripts/landslide_training/output/kkh172patch2_rows.json
```

This produces `kkh172patch2_provenance.json`: for every point, the exact
on-disk folder holding its raw DEM/terrain rasters, and (for InSAR) either
the real HyP3 job that supplied its value or the nearest spatially-covered
job that missed the temporal tolerance window and by how much. Re-run it
any time the underlying data changes; it's a read-only DB + filesystem
scan, safe to run repeatedly.

### Where the expensive raw data actually lives (`./data/`, host-mounted, not just inside the container)

| what | path pattern | notes |
|---|---|---|
| Per-point DEM + 8 terrain derivative rasters (aspect, curvature, flow accumulation, hillshade, roughness, slope, TPI, TWI) | `./data/training_kkh172v1_{pos\|neg}_{index:04d}/dem/glo30.tif` and `.../segment_terrain/*.tif` | From the *original* `kkh172v1` extraction only -- patch runs (`patch1`/`patch2`) provision their own AOI per point but never re-fetch DEM/terrain, so they never grow this folder. **The DB rows that created these folders were purged** (`cleanup.py`) after the `kkh172v1` run finished; folders are matched to `point_id` by their own raster bounds, not a DB lookup -- see `build_provenance_manifest.py`'s docstring. |
| Real ASF HyP3 GAMMA InSAR products (LOS/vertical displacement, coherence, unwrapped phase, amplitude GeoTIFFs + browse images) | `./data/insar/{hyp3_job_id}/extracted/**/*.tif` | 29 real, paid/quota-limited jobs, ~8.4GB total. The single most expensive-to-regenerate artifact in this dataset -- see `{run_id}_provenance.json`'s `insar_jobs` array for the full list with acquisition dates. |
| ERA5 thawing-index daily fetches (feeds `freeze_thaw_frequency`) | `./data/_era5_cache/raw/{grid_lat}_{grid_lon}_{date}.nc` | Shared cache keyed by (rounded grid cell, day), not by point or run -- reused automatically across every run/point that needs the same cell/day. |

### What's real but **not** preserved anywhere reusable

- **SoilGrids** (feeds the thaw-depth model's texture/bulk-density input):
  the ingestion module (`app/ingestion/soilgrids.py`) has no on-disk cache
  at all -- confirmed live, `kkh172patch2`'s gather pass re-issued a fresh
  HTTPS request to `rest.isric.org` for every point even though the same
  points were already fetched for `kkh172patch1`. Only the *derived*
  `freeze_thaw_frequency` value survives; the raw clay/sand/silt/soc/bdod
  properties per point are gone once a run finishes.
- **SMAP** soil-moisture granules, **Sentinel-2** STAC scenes (NDVI/BSI),
  **Hansen GFC** forest-loss tiles, and the per-point **GLiM** lithology
  lookup: none of these write a durable per-point file under `./data/` --
  only the final scalar factor value in the row survives.

If exact reproducibility of these factors matters later (not just the
already-computed scalar), that's a real gap -- the fix would be adding a
local cache to those ingestion modules, not something this dataset can
retroactively provide.

## Regenerating / extending this dataset

- `train_landslide_weights.py` -- full 20-factor extraction from scratch
  (real, slow: DEM, Hansen GFC, GLiM, Open-Meteo, USGS FDSN, Sentinel-2
  STAC, SMAP, ~30 ERA5/CDS day-fetches, *per point*). `--dry-run` for a
  cheap real smoke test first.
- `insar_training_backfill.py` -- computes/submits the minimal real HyP3
  job set covering this dataset's post-Sentinel-1 points. `--check-coverage`
  is free; `--submit-remaining` spends real HyP3 quota.
- `patch_landslide_training_rows.py` -- re-derives `freeze_thaw_frequency`
  + `insar_deformation` against an existing rows file without re-running
  the other 18 factors; auto-refits and writes a report.
- `build_provenance_manifest.py` -- this document's companion, see above.
- `fit_model.py` / `report.py` -- the calibration core (spatially-blocked
  CV, L2-logistic regression, weight recipe) and its report writer; called
  automatically by both extraction scripts above.

## Data source attribution

Real data throughout, no synthetic factor values (only sample *locations*
for negatives are generated, per "Sampling methodology" above):
NASA COOLR, Copernicus Sentinel-1/Sentinel-2 (via ASF/HyP3 and STAC),
Copernicus GLO-30 DEM, ECMWF ERA5 (via Copernicus Climate Data Store),
NASA SMAP, ISRIC SoilGrids, USGS FDSN earthquake catalog, UMD Hansen Global
Forest Change, GLiM (Global Lithological Map), GEM fault database,
OpenStreetMap roads/rivers. Attribute each per that source's own terms if
this dataset or derived work is published or shared externally.
