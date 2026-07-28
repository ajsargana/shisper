# Landslide hazard weight calibration -- run `kkh172_hma`

**NOT AUTO-APPLIED. These proposed weights are a recommendation only. Applying them to any live corridor AOI's config_snapshot (landslide_hazard_weights in config/corridors/*.yaml, followed by /admin/corridors/reload) is a separate, deliberate human decision -- this script never does it.**

Generated: 2026-07-25T14:15:01.378933+00:00

## Sample size caveat

n=172 (86 real COOLR positives, 86 generated pseudo-absence negatives). Negatives are synthetic (random background points excluded near known positives), not confirmed 'nothing happened here' ground truth -- unlike backtest.py's recall-only metric, AUC/confusion-matrix ARE computable here because real negatives exist, but they inherit whatever bias the pseudo-absence sampling strategy has. Treat this as a genuine signal, not a substitute for a real confirmed-negative inventory.

## Cross-validated metrics

- Mean AUC: 0.871 (std 0.047)
- Mean recall: 0.779
- Folds: 5

| fold | AUC | recall | TN | FP | FN | TP |
|---|---|---|---|---|---|---|
| 0 | 0.910 | 0.778 | 16 | 2 | 4 | 14 |
| 1 | 0.882 | 0.824 | 14 | 3 | 3 | 14 |
| 2 | 0.920 | 0.824 | 15 | 2 | 3 | 14 |
| 3 | 0.851 | 0.941 | 9 | 8 | 1 | 16 |
| 4 | 0.789 | 0.529 | 14 | 3 | 8 | 9 |

## Current vs. proposed weights

| factor | current weight | proposed weight | availability % |
|---|---|---|---|
| slope | 0.011 | 0.087 | 100% |
| curvature | 0.008 | 0.076 | 100% |
| terrain_roughness | 0.000 | 0.039 | 100% |
| relative_relief | 0.000 | 0.020 | 100% |
| twi | 0.018 | 0.041 | 100% |
| rainfall_7d | 0.187 | 0.213 | 100% |
| monthly_rainfall_anomaly | 0.103 | 0.117 | 100% |
| soil_moisture | 0.031 | 0.058 | 100% |
| vegetation_loss | 0.027 | 0.016 | 1% |
| bare_soil_index | 0.013 | 0.004 | 2% |
| drainage_density | 0.061 | 0.073 | 100% |
| toe_erosion_proxy | 0.182 | 0.086 | 100% |
| insar_deformation | 0.000 | 0.000 | 0% |
| freeze_thaw_frequency | 0.018 | 0.017 | 91% |
| deforestation_history | 0.005 | 0.004 | 100% |
| lithology_susceptibility | 0.015 | 0.041 | 92% |
| seismic_activity | 0.029 | 0.026 | 100% |
| distance_to_fault_km | 0.150 | 0.086 | 100% |
| road_proximity_km | 0.000 | 0.023 | 100% |
| historical_landslide_density | 0.162 | 0.145 | 100% |
| slope_stability_factor | 0.043 | 0.028 | 91% |
| rain_on_snow_score | 0.138 | 0.000 | 0% |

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
  "seed": 42,
  "positives_source": "live"
}
```
