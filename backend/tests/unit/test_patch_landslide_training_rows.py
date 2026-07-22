import json
from pathlib import Path

from scripts.patch_landslide_training_rows import _checkpoint_path, _load_checkpoint


def test_checkpoint_path_uses_run_id_and_stage():
    path = _checkpoint_path(Path("/tmp/output"), "myrun", "gather")
    assert path == Path("/tmp/output/myrun_gather.jsonl")


def test_load_checkpoint_missing_file_returns_empty_dict():
    assert _load_checkpoint(Path("/tmp/does_not_exist_xyz.jsonl")) == {}


def test_load_checkpoint_reads_real_entries_keyed_by_point_id(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    path.write_text(
        json.dumps({"point_id": "p1", "proxy_index": 0.5}) + "\n"
        + json.dumps({"point_id": "p2", "proxy_index": 0.7}) + "\n",
        encoding="utf-8",
    )
    entries = _load_checkpoint(path)
    assert set(entries) == {"p1", "p2"}
    assert entries["p1"]["proxy_index"] == 0.5


def test_load_checkpoint_skips_blank_lines(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    path.write_text(json.dumps({"point_id": "p1", "proxy_index": 0.5}) + "\n\n\n", encoding="utf-8")
    assert len(_load_checkpoint(path)) == 1


def test_load_checkpoint_later_entry_overwrites_earlier_for_same_point_id(tmp_path):
    # A resumed run re-checkpointing the same point_id (shouldn't normally
    # happen given the resume-skip logic, but the loader itself should be
    # robust to it rather than silently duplicating) keeps the latest entry.
    path = tmp_path / "checkpoint.jsonl"
    path.write_text(
        json.dumps({"point_id": "p1", "proxy_index": 0.1}) + "\n"
        + json.dumps({"point_id": "p1", "proxy_index": 0.9}) + "\n",
        encoding="utf-8",
    )
    entries = _load_checkpoint(path)
    assert len(entries) == 1
    assert entries["p1"]["proxy_index"] == 0.9
