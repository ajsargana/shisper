"""Offline regional weight-calibration pipeline for landslide_hazard_engine.

Not a live plugin -- run manually (`python backend/scripts/train_landslide_weights.py`),
never wired into the arq worker or the event bus. See
docs/research/landslide_hazard_factors_literature_review.md's "Additional
Research" section for the methodology and why L2-logistic regression was
chosen over a full ML model swap. Output is a recommendation report only --
nothing here writes to any live corridor AOI's `config_snapshot`."""
