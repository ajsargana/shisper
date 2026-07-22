# Landslide hazard weight calibration -- run `kkh172patch1`

**NOT AUTO-APPLIED. These proposed weights are a recommendation only. Applying them to any live corridor AOI's config_snapshot (landslide_hazard_weights in config/corridors/*.yaml, followed by /admin/corridors/reload) is a separate, deliberate human decision -- this script never does it.**

Generated: 2026-07-17T18:07:11.757290+00:00

## Sample size caveat

n=157 (77 real COOLR positives, 80 generated pseudo-absence negatives). Negatives are synthetic (random background points excluded near known positives), not confirmed 'nothing happened here' ground truth -- unlike backtest.py's recall-only metric, AUC/confusion-matrix ARE computable here because real negatives exist, but they inherit whatever bias the pseudo-absence sampling strategy has. Treat this as a genuine signal, not a substitute for a real confirmed-negative inventory.

## Cross-validated metrics

- Mean AUC: 0.909 (std 0.055)
- Mean recall: 0.829
- Folds: 5

| fold | AUC | recall | TN | FP | FN | TP |
|---|---|---|---|---|---|---|
| 0 | 0.942 | 0.933 | 12 | 3 | 1 | 14 |
| 1 | 0.839 | 0.733 | 13 | 4 | 4 | 11 |
| 2 | 0.926 | 0.812 | 14 | 2 | 3 | 13 |
| 3 | 0.985 | 1.000 | 16 | 1 | 0 | 16 |
| 4 | 0.853 | 0.667 | 13 | 2 | 5 | 10 |

## Current vs. proposed weights

| factor | current weight | proposed weight | availability % |
|---|---|---|---|
| slope | 0.150 | 0.074 | 100% |
| curvature | 0.050 | 0.011 | 100% |
| terrain_roughness | 0.030 | 0.000 | 100% |
| relative_relief | 0.040 | 0.000 | 100% |
| twi | 0.050 | 0.039 | 100% |
| rainfall_7d | 0.120 | 0.244 | 100% |
| monthly_rainfall_anomaly | 0.050 | 0.118 | 100% |
| soil_moisture | 0.080 | 0.049 | 23% |
| vegetation_loss | 0.060 | 0.028 | 4% |
| bare_soil_index | 0.040 | 0.013 | 5% |
| drainage_density | 0.030 | 0.041 | 100% |
| toe_erosion_proxy | 0.060 | 0.000 | 0% |
| insar_deformation | 0.150 | 0.000 | 9% |
| freeze_thaw_frequency | 0.050 | 0.013 | 85% |
| deforestation_history | 0.040 | 0.008 | 99% |
| lithology_susceptibility | 0.040 | 0.017 | 90% |
| seismic_activity | 0.080 | 0.045 | 100% |
| distance_to_fault_km | 0.040 | 0.143 | 100% |
| road_proximity_km | 0.020 | 0.188 | 100% |
| historical_landslide_density | 0.020 | 0.169 | 100% |

## Metadata

```json
{
  "corridor_code": "thakot_dasu_kkh",
  "source_rows_path": "/srv/app/scripts/landslide_training/output/kkh172v1_rows.json",
  "proxy_scale": [
    0.11813543342456809,
    0.25346868231805264
  ],
  "n_anchoring_pairs": 36
}
```
