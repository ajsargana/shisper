# Landslide hazard weight calibration -- run `kkh172patch3`

**NOT AUTO-APPLIED. These proposed weights are a recommendation only. Applying them to any live corridor AOI's config_snapshot (landslide_hazard_weights in config/corridors/*.yaml, followed by /admin/corridors/reload) is a separate, deliberate human decision -- this script never does it.**

Generated: 2026-07-18T11:42:28.324237+00:00

## Sample size caveat

n=157 (77 real COOLR positives, 80 generated pseudo-absence negatives). Negatives are synthetic (random background points excluded near known positives), not confirmed 'nothing happened here' ground truth -- unlike backtest.py's recall-only metric, AUC/confusion-matrix ARE computable here because real negatives exist, but they inherit whatever bias the pseudo-absence sampling strategy has. Treat this as a genuine signal, not a substitute for a real confirmed-negative inventory.

## Cross-validated metrics

- Mean AUC: 0.896 (std 0.035)
- Mean recall: 0.716
- Folds: 5

| fold | AUC | recall | TN | FP | FN | TP |
|---|---|---|---|---|---|---|
| 0 | 0.924 | 0.933 | 10 | 5 | 1 | 14 |
| 1 | 0.831 | 0.600 | 13 | 4 | 6 | 9 |
| 2 | 0.891 | 0.625 | 15 | 1 | 6 | 10 |
| 3 | 0.926 | 0.688 | 17 | 0 | 5 | 11 |
| 4 | 0.907 | 0.733 | 14 | 1 | 4 | 11 |

## Current vs. proposed weights

| factor | current weight | proposed weight | availability % |
|---|---|---|---|
| slope | 0.150 | 0.014 | 100% |
| curvature | 0.050 | 0.011 | 100% |
| terrain_roughness | 0.030 | 0.000 | 100% |
| relative_relief | 0.040 | 0.000 | 100% |
| twi | 0.050 | 0.024 | 100% |
| rainfall_7d | 0.120 | 0.259 | 100% |
| monthly_rainfall_anomaly | 0.050 | 0.127 | 100% |
| soil_moisture | 0.080 | 0.054 | 23% |
| vegetation_loss | 0.060 | 0.032 | 4% |
| bare_soil_index | 0.040 | 0.012 | 5% |
| drainage_density | 0.030 | 0.095 | 100% |
| toe_erosion_proxy | 0.060 | 0.000 | 0% |
| insar_deformation | 0.150 | 0.000 | 20% |
| freeze_thaw_frequency | 0.050 | 0.041 | 88% |
| deforestation_history | 0.040 | 0.006 | 99% |
| lithology_susceptibility | 0.040 | 0.018 | 90% |
| seismic_activity | 0.080 | 0.050 | 100% |
| distance_to_fault_km | 0.040 | 0.174 | 100% |
| road_proximity_km | 0.020 | 0.000 *(EXCLUDED from fit -- see below)* | 100% |
| historical_landslide_density | 0.020 | 0.207 | 100% |
| slope_stability_factor | 0.000 | 0.076 | 88% |

## Excluded factors

The following factor(s) were deliberately excluded from this fit -- `proposed weight` above is forced to `0.000` for them, not a model-computed near-zero coefficient. Their current weight's share of the total budget was redistributed across the remaining, fitted factors rather than silently dropped. See `metadata.exclusion_reason` below for why.

- `road_proximity_km` (availability 100%, current weight 0.020)

## Metadata

```json
{
  "corridor_code": "thakot_dasu_kkh",
  "source_rows_path": "scripts/landslide_training/output/kkh172patch2_rows_slope_stability.json",
  "exclusion_reason": [
    "road_proximity_km excluded -- see kkh172patch2_excl_road metadata for the full reasoning."
  ],
  "new_factor_note": "slope_stability_factor added: real infinite-slope factor of safety using slope + active-layer thaw depth (failure-plane depth) + moisture + real per-point SoilGrids texture (friction angle/cohesion derived from clay/soc, not fixed constants) where available (138/157 points, 87.9%). Tested standalone first: AUC 0.530 (near chance) -- median FS for positives (1.41) and negatives (1.44) are nearly identical. A first prototype using ONE fixed friction-angle/cohesion constant for all 157 points scored even worse (AUC 0.512), confirming real per-point texture is at least directionally the right fix, but the residual weak separation suggests the same negative-sampling limitation already diagnosed for road_proximity_km/slope: pseudo-absence points are random locations that may never have been observed to fail, not verified-stable ground, which caps any purely terrain/geotechnical predictors static discriminative power against this specific negative set."
}
```
