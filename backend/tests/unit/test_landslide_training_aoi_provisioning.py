from types import SimpleNamespace
from unittest.mock import AsyncMock

from scripts.landslide_training.aoi_provisioning import create_training_aoi

# Regression tests for a real bug: `create_training_aoi` used to always
# insert, so a resumed run (`train_landslide_weights.py --run-id`) re-requesting
# a point that was in-flight (AOI already committed) when a previous attempt
# was interrupted before that point got checkpointed would hit AOI.code's
# real unique constraint and fail instantly, on every future resume, since
# nothing ever cleared the stale row.


async def test_create_training_aoi_reuses_existing_row_for_same_code():
    existing_aoi = SimpleNamespace(id="existing-aoi-id", code="training_run1_pos_0003")
    db = AsyncMock()
    db.execute.return_value = SimpleNamespace(scalar_one_or_none=lambda: existing_aoi)

    result = await create_training_aoi(db, "run1", label=1, index=3, lat=35.0, lon=74.0)

    assert result is existing_aoi
    db.add.assert_not_called()
    db.commit.assert_not_called()


async def test_create_training_aoi_creates_new_row_when_none_exists():
    db = AsyncMock()
    db.execute.return_value = SimpleNamespace(scalar_one_or_none=lambda: None)

    result = await create_training_aoi(db, "run1", label=0, index=7, lat=35.0, lon=74.0)

    db.add.assert_called_once()
    added = db.add.call_args[0][0]
    assert added.code == "training_run1_neg_0007"
    assert result is added
