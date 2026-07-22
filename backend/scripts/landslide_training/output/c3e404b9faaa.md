# Landslide hazard weight calibration -- run `c3e404b9faaa`

**NOT AUTO-APPLIED. These proposed weights are a recommendation only. Applying them to any live corridor AOI's config_snapshot (landslide_hazard_weights in config/corridors/*.yaml, followed by /admin/corridors/reload) is a separate, deliberate human decision -- this script never does it.**

Generated: 2026-07-11T18:20:14.313485+00:00

## Sample size caveat

n=4 (2 real COOLR positives, 2 generated pseudo-absence negatives). Negatives are synthetic (random background points excluded near known positives), not confirmed 'nothing happened here' ground truth -- unlike backtest.py's recall-only metric, AUC/confusion-matrix ARE computable here because real negatives exist, but they inherit whatever bias the pseudo-absence sampling strategy has. Treat this as a genuine signal, not a substitute for a real confirmed-negative inventory.

## Cross-validated metrics

- Mean AUC: 1.000 (std 0.000)
- Mean recall: 1.000
- Folds: 2

| fold | AUC | recall | TN | FP | FN | TP |
|---|---|---|---|---|---|---|
| 0 | 1.000 | 1.000 | 1 | 0 | 0 | 1 |
| 1 | 1.000 | 1.000 | 1 | 0 | 0 | 1 |

## Current vs. proposed weights

| factor | current weight | proposed weight | availability % |
|---|---|---|---|
| slope | 0.150 | 0.024 | 100% |
| curvature | 0.050 | 0.013 | 100% |
| terrain_roughness | 0.030 | 0.000 | 100% |
| relative_relief | 0.040 | 0.000 | 100% |
| twi | 0.050 | 0.011 | 100% |
| rainfall_7d | 0.120 | 0.124 | 100% |
| monthly_rainfall_anomaly | 0.050 | 0.431 | 100% |
| soil_moisture | 0.080 | 0.000 | 0% |
| vegetation_loss | 0.060 | 0.000 | 0% |
| bare_soil_index | 0.040 | 0.000 | 0% |
| drainage_density | 0.030 | 0.148 | 100% |
| toe_erosion_proxy | 0.060 | 0.000 | 0% |
| insar_deformation | 0.150 | 0.000 | 0% |
| freeze_thaw_frequency | 0.050 | 0.065 | 100% |
| deforestation_history | 0.040 | 0.000 | 100% |
| lithology_susceptibility | 0.040 | 0.068 | 100% |
| seismic_activity | 0.080 | 0.006 | 100% |
| distance_to_fault_km | 0.040 | 0.152 | 100% |
| road_proximity_km | 0.020 | 0.158 | 100% |
| historical_landslide_density | 0.020 | 0.000 | 100% |

## Metadata

```json
{
  "corridor_code": "thakot_dasu_kkh",
  "buffer_km": 75.0,
  "exclusion_km": 1.0,
  "training_bbox": [
    71.9338280273697,
    34.02685222432431,
    74.14987988902918,
    36.054962132439115
  ],
  "seed": null,
  "include_optical_requested": false
}
```
