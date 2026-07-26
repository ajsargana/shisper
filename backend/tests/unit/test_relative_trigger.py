"""The stability rules are the whole reason this layer exists, so they are what
these tests pin down: an alarm that flips on and off between cycles is worse
than no alarm, and a segment with no basis to judge must not read as an
all-clear."""

from datetime import datetime, timedelta, timezone

from app.plugins.landslide_hazard_engine.relative_trigger import (
    NO_TRIGGER,
    evaluate,
)

NOW = datetime(2026, 7, 26, tzinfo=timezone.utc)
CUTS = {"50": 12.0, "75": 35.0, "90": 66.0, "95": 87.0, "97": 107.0, "99": 143.0}


def test_no_climatology_is_not_an_all_clear():
    r = evaluate(120.0, None, {}, NOW)
    assert r.grade == NO_TRIGGER
    assert r.rain7d_pct is None
    assert "no segment climatology" in r.reason


def test_no_rainfall_reading_is_not_an_all_clear():
    r = evaluate(None, CUTS, {}, NOW)
    assert r.grade == NO_TRIGGER
    assert r.rain7d_pct is None


def test_alert_arms_immediately_above_p97():
    r = evaluate(115.0, CUTS, {}, NOW)
    assert r.grade == "ALERT"
    assert r.rain7d_pct == 97.0


def test_watch_needs_two_consecutive_cycles():
    # first qualifying cycle: clears p90 but must not alarm yet
    first = evaluate(70.0, CUTS, {}, NOW)
    assert first.grade == NO_TRIGGER
    assert first.rain7d_pct == 90.0
    assert "arming" in first.reason  # and says so, rather than "below cut"

    # second consecutive cycle arms it
    second = evaluate(70.0, CUTS, {"WATCH": [NOW - timedelta(days=1)]}, NOW)
    assert second.grade == "WATCH"


def test_watch_holds_through_its_dwell_instead_of_flapping():
    # rain has dropped below the cut, but WATCH qualified yesterday
    r = evaluate(10.0, CUTS, {"WATCH": [NOW - timedelta(days=1)]}, NOW)
    assert r.grade == "WATCH"
    assert "dwell" in r.reason


def test_dwell_expires_rather_than_latching_forever():
    r = evaluate(10.0, CUTS, {"WATCH": [NOW - timedelta(days=5)]}, NOW)
    assert r.grade == NO_TRIGGER


def test_quiet_day_is_a_real_no_trigger():
    r = evaluate(5.0, CUTS, {}, NOW)
    assert r.grade == NO_TRIGGER
    assert r.rain7d_pct == 0.0
    assert "below" in r.reason


def test_cuts_are_per_segment_so_the_same_rain_grades_differently():
    """A wetter segment's p90 sits far higher, so identical rainfall that is
    unusual on a dry segment is ordinary on a wet one. This is the property an
    absolute cutoff cannot have."""
    dry = {"90": 57.6, "97": 93.3}
    wet = {"90": 91.8, "97": 148.7}
    assert evaluate(95.0, dry, {}, NOW).grade == "ALERT"
    assert evaluate(95.0, wet, {}, NOW).grade == NO_TRIGGER
