import numpy as np

from app.plugins.cloud_mask.core import cloud_mask_from_brightness, cloud_mask_from_scl


def test_cloud_mask_from_scl_flags_bad_classes():
    # 4=vegetation (good), 6=water (good), 9=cloud high prob (bad), 3=cloud shadow (bad)
    scl = np.array([[4, 6], [9, 3]])
    mask = cloud_mask_from_scl(scl)
    assert not mask[0, 0]
    assert not mask[0, 1]
    assert mask[1, 0]
    assert mask[1, 1]


def test_cloud_mask_from_scl_keeps_snow():
    scl = np.array([[11]])  # snow is a real surface class, not an obscuration
    assert not cloud_mask_from_scl(scl)[0, 0]


def test_cloud_mask_from_brightness_flags_bright_pixels():
    blue = np.array([[500, 5000]])
    mask = cloud_mask_from_brightness(blue, threshold=3000.0)
    assert not mask[0, 0]
    assert mask[0, 1]
