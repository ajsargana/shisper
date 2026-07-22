import numpy as np
import pytest

from app.ingestion.land_cover import CLASS_LABELS, class_histogram, dominant_class


def test_class_histogram_counts_real_codes_and_excludes_nodata():
    # Real ESA WorldCover codes verified live for this corridor: 10 (tree
    # cover), 30 (grassland), 80 (water), plus nodata (0) that must be excluded.
    pixels = np.array([[10, 10, 10, 30], [30, 80, 0, 0]])
    hist = class_histogram(pixels)
    assert hist == {10: 3, 30: 2, 80: 1}


def test_class_histogram_empty_when_all_nodata():
    pixels = np.zeros((3, 3), dtype=np.uint8)
    assert class_histogram(pixels) == {}


def test_dominant_class_picks_highest_count():
    hist = {10: 100, 30: 250, 80: 5}
    code, label = dominant_class(hist)
    assert code == 30
    assert label == CLASS_LABELS[30]


def test_dominant_class_raises_on_empty_histogram():
    with pytest.raises(ValueError):
        dominant_class({})


def test_dominant_class_labels_unknown_code_gracefully():
    code, label = dominant_class({999: 5})
    assert code == 999
    assert "Unknown" in label
