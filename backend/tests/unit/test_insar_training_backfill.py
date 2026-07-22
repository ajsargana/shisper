import json
from datetime import datetime, timezone

from scripts.insar_training_backfill import (
    _NOT_YET_FAILED_STATUSES,
    _load_submission_checkpoint,
    compute_coverage_windows,
)


def _d(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def test_compute_coverage_windows_empty_input():
    assert compute_coverage_windows([]) == []


def test_compute_coverage_windows_single_cluster_for_close_dates():
    dates = [_d("2015-01-01"), _d("2015-01-05"), _d("2015-01-10")]
    windows = compute_coverage_windows(dates, window_days=24)
    assert len(windows) == 1
    # Midpoint of Jan 1/5/10 should land within the cluster's own span.
    assert _d("2015-01-01") <= windows[0] <= _d("2015-01-10")


def test_compute_coverage_windows_splits_far_apart_dates():
    dates = [_d("2015-01-01"), _d("2016-06-01"), _d("2018-03-01")]
    windows = compute_coverage_windows(dates, window_days=24)
    assert len(windows) == 3


def test_compute_coverage_windows_boundary_at_exactly_window_days():
    start = _d("2015-01-01")
    within = _d("2015-01-24")   # 23 days later -- within window
    outside = _d("2015-01-26")  # 25 days later -- starts a new cluster
    windows = compute_coverage_windows([start, within, outside], window_days=24)
    assert len(windows) == 2


def test_compute_coverage_windows_every_point_covered_by_some_window_within_range():
    dates = [_d("2007-07-02"), _d("2010-03-15"), _d("2015-01-01"), _d("2015-01-20"), _d("2018-06-01")]
    windows = compute_coverage_windows(dates, window_days=24)
    # Every real date must be within 24 days of SOME returned window target
    # (the whole point: a job's ~24-day baseline centered near the target
    # should be able to bracket it).
    for d in dates:
        assert any(abs((d - w).days) <= 24 for w in windows)


# ---- submission checkpoint ---------------------------------------------

def test_load_submission_checkpoint_missing_file_returns_empty(tmp_path):
    assert _load_submission_checkpoint(tmp_path / "does_not_exist.jsonl") == []


def test_load_submission_checkpoint_reads_real_entries(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    path.write_text(
        json.dumps({"target_date": "2015-01-01T00:00:00+00:00", "hyp3_job_id": "abc"}) + "\n"
        + json.dumps({"target_date": "2016-06-01T00:00:00+00:00", "hyp3_job_id": "def"}) + "\n",
        encoding="utf-8",
    )
    entries = _load_submission_checkpoint(path)
    assert len(entries) == 2
    assert entries[0]["hyp3_job_id"] == "abc"


def test_load_submission_checkpoint_skips_blank_lines(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    path.write_text(json.dumps({"target_date": "2015-01-01T00:00:00+00:00", "hyp3_job_id": "abc"}) + "\n\n\n", encoding="utf-8")
    assert len(_load_submission_checkpoint(path)) == 1


def test_not_yet_failed_statuses_covers_real_hyp3_uppercase_codes():
    # Regression test for a real case-sensitivity bug caught before it could
    # cause a duplicate submission on resume: real HyP3 status codes are
    # uppercase, only this codebase's own post-processing marker is lowercase.
    assert "PENDING" in _NOT_YET_FAILED_STATUSES
    assert "RUNNING" in _NOT_YET_FAILED_STATUSES
    assert "SUCCEEDED" in _NOT_YET_FAILED_STATUSES
    assert "processed" in _NOT_YET_FAILED_STATUSES
    assert "FAILED" not in _NOT_YET_FAILED_STATUSES
