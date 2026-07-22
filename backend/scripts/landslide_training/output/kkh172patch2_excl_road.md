# Landslide hazard weight calibration -- run `kkh172patch2_excl_road`

**NOT AUTO-APPLIED. These proposed weights are a recommendation only. Applying them to any live corridor AOI's config_snapshot (landslide_hazard_weights in config/corridors/*.yaml, followed by /admin/corridors/reload) is a separate, deliberate human decision -- this script never does it.**

Generated: 2026-07-18T10:17:02.308184+00:00

## Sample size caveat

n=157 (77 real COOLR positives, 80 generated pseudo-absence negatives). Negatives are synthetic (random background points excluded near known positives), not confirmed 'nothing happened here' ground truth -- unlike backtest.py's recall-only metric, AUC/confusion-matrix ARE computable here because real negatives exist, but they inherit whatever bias the pseudo-absence sampling strategy has. Treat this as a genuine signal, not a substitute for a real confirmed-negative inventory.

## Cross-validated metrics

- Mean AUC: 0.887 (std 0.035)
- Mean recall: 0.664
- Folds: 5

| fold | AUC | recall | TN | FP | FN | TP |
|---|---|---|---|---|---|---|
| 0 | 0.907 | 0.867 | 10 | 5 | 2 | 13 |
| 1 | 0.824 | 0.600 | 14 | 3 | 6 | 9 |
| 2 | 0.879 | 0.500 | 14 | 2 | 8 | 8 |
| 3 | 0.926 | 0.688 | 16 | 1 | 5 | 11 |
| 4 | 0.898 | 0.667 | 14 | 1 | 5 | 10 |

## Current vs. proposed weights

| factor | current weight | proposed weight | availability % |
|---|---|---|---|
| slope | 0.150 | 0.031 | 100% |
| curvature | 0.050 | 0.014 | 100% |
| terrain_roughness | 0.030 | 0.000 | 100% |
| relative_relief | 0.040 | 0.000 | 100% |
| twi | 0.050 | 0.034 | 100% |
| rainfall_7d | 0.120 | 0.273 | 100% |
| monthly_rainfall_anomaly | 0.050 | 0.129 | 100% |
| soil_moisture | 0.080 | 0.064 | 23% |
| vegetation_loss | 0.060 | 0.036 | 4% |
| bare_soil_index | 0.040 | 0.014 | 5% |
| drainage_density | 0.030 | 0.091 | 100% |
| toe_erosion_proxy | 0.060 | 0.000 | 0% |
| insar_deformation | 0.150 | 0.000 | 20% |
| freeze_thaw_frequency | 0.050 | 0.026 | 88% |
| deforestation_history | 0.040 | 0.007 | 99% |
| lithology_susceptibility | 0.040 | 0.016 | 90% |
| seismic_activity | 0.080 | 0.056 | 100% |
| distance_to_fault_km | 0.040 | 0.185 | 100% |
| road_proximity_km | 0.020 | 0.000 *(EXCLUDED from fit -- see below)* | 100% |
| historical_landslide_density | 0.020 | 0.224 | 100% |

## Excluded factors

The following factor(s) were deliberately excluded from this fit -- `proposed weight` above is forced to `0.000` for them, not a model-computed near-zero coefficient. Their current weight's share of the total budget was redistributed across the remaining, fitted factors rather than silently dropped. See `metadata.exclusion_reason` below for why.

- `road_proximity_km` (availability 100%, current weight 0.020)

## Metadata

```json
{
  "corridor_code": "thakot_dasu_kkh",
  "source_rows_path": "scripts/landslide_training/output/kkh172patch2_rows.json",
  "exclusion_reason": [
    "road_proximity_km excluded: real positives (COOLR reports, documented because they threatened/blocked accessible infrastructure) and the uniformly-sampled negatives (drawn anywhere across a 75km-buffered bbox, mostly remote roadless high-mountain terrain) had almost non-overlapping road-distance distributions -- median positive 152m from a road vs median negative 2.28km, only 8/80 negatives closer than the median positive. kkh172patch2 proposed a ~9x weight increase (0.020 -> 0.188) for this factor that could not be trusted to reflect real graded hazard rather than which sampling process produced a given point. Excluded rather than road-distance-matched-and-refit (the more rigorous fix, deferred as a multi-hour full re-extraction) per explicit decision to recalibrate on existing data instead."
  ]
}
```
