# Landslide hazard weight calibration -- run `kkh172patch4`

**NOT AUTO-APPLIED. These proposed weights are a recommendation only. Applying them to any live corridor AOI's config_snapshot (landslide_hazard_weights in config/corridors/*.yaml, followed by /admin/corridors/reload) is a separate, deliberate human decision -- this script never does it.**

Generated: 2026-07-19T07:42:45.099191+00:00

## Sample size caveat

n=157 (77 real COOLR positives, 80 generated pseudo-absence negatives). Negatives are synthetic (random background points excluded near known positives), not confirmed 'nothing happened here' ground truth -- unlike backtest.py's recall-only metric, AUC/confusion-matrix ARE computable here because real negatives exist, but they inherit whatever bias the pseudo-absence sampling strategy has. Treat this as a genuine signal, not a substitute for a real confirmed-negative inventory.

## Cross-validated metrics

- Mean AUC: 0.921 (std 0.039)
- Mean recall: 0.753
- Folds: 5

| fold | AUC | recall | TN | FP | FN | TP |
|---|---|---|---|---|---|---|
| 0 | 0.956 | 0.933 | 9 | 6 | 1 | 14 |
| 1 | 0.851 | 0.667 | 14 | 3 | 5 | 10 |
| 2 | 0.906 | 0.750 | 15 | 1 | 4 | 12 |
| 3 | 0.949 | 0.812 | 16 | 1 | 3 | 13 |
| 4 | 0.942 | 0.600 | 14 | 1 | 6 | 9 |

## Current vs. proposed weights

| factor | current weight | proposed weight | availability % |
|---|---|---|---|
| slope | 0.014 | 0.017 | 100% |
| curvature | 0.011 | 0.010 | 100% |
| terrain_roughness | 0.000 | 0.000 | 100% |
| relative_relief | 0.000 | 0.000 | 100% |
| twi | 0.024 | 0.014 | 100% |
| rainfall_7d | 0.259 | 0.212 | 100% |
| monthly_rainfall_anomaly | 0.127 | 0.116 | 100% |
| soil_moisture | 0.054 | 0.052 | 100% |
| vegetation_loss | 0.032 | 0.028 | 4% |
| bare_soil_index | 0.012 | 0.010 | 5% |
| drainage_density | 0.095 | 0.088 | 100% |
| toe_erosion_proxy | 0.000 | 0.201 | 100% |
| insar_deformation | 0.000 | 0.000 | 20% |
| freeze_thaw_frequency | 0.041 | 0.023 | 88% |
| deforestation_history | 0.006 | 0.005 | 99% |
| lithology_susceptibility | 0.018 | 0.015 | 90% |
| seismic_activity | 0.050 | 0.039 | 100% |
| distance_to_fault_km | 0.174 | 0.149 | 100% |
| road_proximity_km | 0.000 | 0.000 *(EXCLUDED from fit -- see below)* | 100% |
| historical_landslide_density | 0.207 | 0.168 | 100% |
| slope_stability_factor | 0.076 | 0.052 | 88% |

## Excluded factors

The following factor(s) were deliberately excluded from this fit -- `proposed weight` above is forced to `0.000` for them, not a model-computed near-zero coefficient. Their current weight's share of the total budget was redistributed across the remaining, fitted factors rather than silently dropped. See `metadata.exclusion_reason` below for why.

- `road_proximity_km` (availability 100%, current weight 0.000)

## Metadata

```json
{
  "corridor_code": "thakot_dasu_kkh",
  "notes": "Re-fit on the fully-patched kkh172patch2 dataset (toe_erosion_proxy river-timing fix, soil_moisture ERA5 fallback, slope_stability_factor) -- supersedes kkh172patch3, which predates all three fixes.",
  "rows_source": "scripts/landslide_training/output/kkh172patch2_rows_slope_stability_toe_erosion_soilmoisture.json"
}
```
