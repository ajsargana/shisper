import json

from scripts.run_backtest_checkpointed import _load_checkpoint, _save_checkpoint


def test_load_checkpoint_returns_empty_results_when_file_missing(tmp_path):
    checkpoint = _load_checkpoint(tmp_path / "does_not_exist.json")
    assert checkpoint == {"results": {}}


def test_save_then_load_checkpoint_roundtrips(tmp_path):
    path = tmp_path / "corridor.json"
    checkpoint = {"results": {"event-1": {"skipped": False, "resimulated_risk_level": "elevated"}}}

    _save_checkpoint(path, checkpoint)
    reloaded = _load_checkpoint(path)

    assert reloaded["results"] == checkpoint["results"]
    assert "updated_at" in reloaded


def test_save_checkpoint_writes_atomically_leaving_no_tmp_file(tmp_path):
    path = tmp_path / "nested" / "corridor.json"
    _save_checkpoint(path, {"results": {}})

    assert path.exists()
    assert not path.with_suffix(".json.tmp").exists()


def test_save_checkpoint_overwrites_previous_contents(tmp_path):
    path = tmp_path / "corridor.json"
    _save_checkpoint(path, {"results": {"event-1": {"skipped": True}}})
    _save_checkpoint(path, {"results": {"event-1": {"skipped": True}, "event-2": {"skipped": False}}})

    with open(path) as f:
        on_disk = json.load(f)
    assert set(on_disk["results"].keys()) == {"event-1", "event-2"}
