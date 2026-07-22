import re

from app.db.models.road_features import ROAD_HIGHWAY_CLASSES
from app.ingestion.osm_roads import HIGHWAY_CLASS_PATTERN


def test_highway_class_pattern_matches_every_configured_class():
    for cls in ROAD_HIGHWAY_CLASSES:
        assert re.match(HIGHWAY_CLASS_PATTERN, cls) is not None


def test_highway_class_pattern_rejects_unlisted_classes():
    for cls in ("residential", "footway", "service", "track", "path"):
        assert re.match(HIGHWAY_CLASS_PATTERN, cls) is None


def test_highway_class_pattern_is_anchored_not_a_substring_match():
    # "primary_link" should not match a pattern anchored to "primary" exactly.
    assert re.match(HIGHWAY_CLASS_PATTERN, "primary_link") is None
