

from types import SimpleNamespace

import pytest

from app.ingestion import insar_hyp3
from app.ingestion.insar_hyp3 import check_and_process_insar_jobs, find_coherent_pair


class FakeScene:
    def __init__(self, scene_name, start_time, path_number, flight_direction, footprint_coords):
        self.properties = {
            "sceneName": scene_name,
            "startTime": start_time,
            "pathNumber": path_number,
            "flightDirection": flight_direction,
        }
        self.geometry = {"type": "Polygon", "coordinates": [footprint_coords]}


CORRIDOR_BBOX = (72.9, 34.7, 73.3, 35.3)

# A footprint that fully contains the corridor bbox (real-shape rectangle, generous margin).
FULL_COVERAGE_FOOTPRINT = [
    (72.0, 33.5), (74.0, 33.5), (74.0, 36.0), (72.0, 36.0), (72.0, 33.5),
]
# A footprint that only clips the corridor's northern edge (like the real
# frame 113 case found live -- doesn't fully contain the bbox).
PARTIAL_COVERAGE_FOOTPRINT = [
    (72.0, 35.2), (74.0, 35.2), (74.0, 37.0), (72.0, 37.0), (72.0, 35.2),
]


def _patch_search(monkeypatch, scenes):
    import asf_search

    monkeypatch.setattr(asf_search, "search", lambda **kwargs: scenes)


def test_find_coherent_pair_picks_shortest_baseline_same_orbit(monkeypatch):
    scenes = [
        FakeScene("REF_A", "2026-06-11T13:05:06Z", 100, "ASCENDING", FULL_COVERAGE_FOOTPRINT),
        FakeScene("SEC_A_12D", "2026-06-23T13:05:06Z", 100, "ASCENDING", FULL_COVERAGE_FOOTPRINT),
        FakeScene("SEC_A_24D", "2026-07-05T13:05:06Z", 100, "ASCENDING", FULL_COVERAGE_FOOTPRINT),
    ]
    _patch_search(monkeypatch, scenes)

    pair = find_coherent_pair(CORRIDOR_BBOX)
    assert pair is not None
    assert pair["reference_scene"] == "REF_A"
    assert pair["secondary_scene"] == "SEC_A_12D"  # shorter baseline preferred over the 24-day one
    assert pair["temporal_baseline_days"] == 12


def test_find_coherent_pair_excludes_frames_not_fully_covering_corridor(monkeypatch):
    scenes = [
        FakeScene("PARTIAL_1", "2026-06-11T13:05:06Z", 100, "ASCENDING", PARTIAL_COVERAGE_FOOTPRINT),
        FakeScene("PARTIAL_2", "2026-06-23T13:05:05Z", 100, "ASCENDING", PARTIAL_COVERAGE_FOOTPRINT),
    ]
    _patch_search(monkeypatch, scenes)

    pair = find_coherent_pair(CORRIDOR_BBOX)
    assert pair is None


def test_find_coherent_pair_does_not_mix_different_orbits_or_directions(monkeypatch):
    scenes = [
        FakeScene("ASC_100", "2026-06-11T13:05:06Z", 100, "ASCENDING", FULL_COVERAGE_FOOTPRINT),
        FakeScene("DESC_107", "2026-06-17T01:06:43Z", 107, "DESCENDING", FULL_COVERAGE_FOOTPRINT),
    ]
    _patch_search(monkeypatch, scenes)

    # Only one scene per (orbit, direction) group -- no real pair possible.
    pair = find_coherent_pair(CORRIDOR_BBOX)
    assert pair is None


def test_find_coherent_pair_respects_max_temporal_baseline(monkeypatch):
    scenes = [
        FakeScene("REF", "2026-01-01T13:05:06Z", 100, "ASCENDING", FULL_COVERAGE_FOOTPRINT),
        FakeScene("TOO_FAR", "2026-03-01T13:05:06Z", 100, "ASCENDING", FULL_COVERAGE_FOOTPRINT),
    ]
    _patch_search(monkeypatch, scenes)

    pair = find_coherent_pair(CORRIDOR_BBOX)
    assert pair is None  # ~60 days apart, exceeds MAX_TEMPORAL_BASELINE_DAYS


# ---- check_and_process_insar_jobs -- per-job commit regression ---------------
#
# Real bug: `db.commit()` used to only run once, after the whole
# `pending_jobs` loop finished. `_extract_segment_metrics`'s real per-segment
# rasterio masking across a 100+-segment corridor is genuinely slow enough to
# exceed the worker's job timeout -- when that happened mid-loop, the whole
# poll got killed and *everything* rolled back, including jobs that had
# already finished processing earlier in the same loop. Live-observed: 12+
# hours of the poll cron silently redoing the same work and never committing
# anything. These tests pin down that each job's outcome is durable on its
# own, independent of what happens to jobs later in the same batch.

class _FakeAsyncSession:
    def __init__(self, jobs):
        self._jobs = jobs
        self.commit_calls = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def execute(self, *args, **kwargs):
        return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: self._jobs))

    async def commit(self):
        self.commit_calls += 1


class _FakeHyp3Job:
    def __init__(self, succeeded=True):
        self._succeeded = succeeded
        self.files = [{"filename": "product.zip", "url": "https://example.test/product.zip"}]

    def running(self):
        return False

    def pending(self):
        return False

    def failed(self):
        return not self._succeeded

    def download_files(self, location):
        # Real path presence isn't exercised here -- `_extract_segment_metrics`
        # itself is monkeypatched out in these tests, so this just needs to
        # return something with a non-.zip-free real-looking shape.
        return [SimpleNamespace(suffix=".zip")]


def _make_fake_job(hyp3_job_id: str):
    return SimpleNamespace(
        id=hyp3_job_id, hyp3_job_id=hyp3_job_id, status="RUNNING",
        completed_at=None, product_urls=None, error_message=None,
    )


async def test_earlier_jobs_own_commit_survives_a_later_jobs_extraction_failure(monkeypatch):
    job_ok = _make_fake_job("job-ok")
    job_boom = _make_fake_job("job-boom")
    session = _FakeAsyncSession([job_ok, job_boom])

    monkeypatch.setattr(insar_hyp3, "get_sessionmaker", lambda: (lambda: session))
    monkeypatch.setattr(insar_hyp3, "_hyp3_session", lambda: SimpleNamespace(
        get_job_by_id=lambda job_id: _FakeHyp3Job(succeeded=True)
    ))

    async def fake_extract(db, job, los_path, vert_path, corr_path):
        if job.hyp3_job_id == "job-boom":
            raise TimeoutError("simulated: real per-segment extraction exceeded the job timeout")
        return 42

    monkeypatch.setattr(insar_hyp3, "_extract_segment_metrics", fake_extract)

    class _FakeZipFile:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def extractall(self, d):
            pass

    monkeypatch.setattr(insar_hyp3, "zipfile", SimpleNamespace(ZipFile=_FakeZipFile))
    monkeypatch.setattr(
        insar_hyp3.Path, "rglob",
        lambda self, pattern: iter([SimpleNamespace(suffix=".tif")]) if "los" in pattern else iter([]),
    )

    results = await check_and_process_insar_jobs()

    # The real regression: job_ok's outcome must be durable (its own commit
    # already fired) even though job_boom -- processed later in the same
    # batch -- blew up. Before the fix, only one commit fired at the very
    # end, so job_boom's exception never even got the chance to roll
    # anything back -- but neither had job_ok's progress been saved yet
    # either if the loop itself had been killed by a real timeout mid-way.
    assert job_ok.status == "processed"
    assert job_boom.status == "SUCCEEDED"  # extraction failed, stayed at SUCCEEDED for retry
    assert session.commit_calls == 2  # one per job, not one for the whole batch
    assert len(results["errors"]) == 1
    assert "job-boom" in results["errors"][0]


async def test_still_pending_job_commits_its_status_refresh(monkeypatch):
    job = _make_fake_job("job-pending")
    session = _FakeAsyncSession([job])

    monkeypatch.setattr(insar_hyp3, "get_sessionmaker", lambda: (lambda: session))
    fake_hyp3_job = SimpleNamespace(
        running=lambda: True, pending=lambda: False, status_code="RUNNING",
    )
    monkeypatch.setattr(insar_hyp3, "_hyp3_session", lambda: SimpleNamespace(
        get_job_by_id=lambda job_id: fake_hyp3_job
    ))

    results = await check_and_process_insar_jobs()

    assert results["still_pending"] == 1
    assert session.commit_calls == 1
