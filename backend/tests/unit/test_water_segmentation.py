import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import Point

from app.plugins.water_segmentation.core import compute_ndwi, polygon_nearest_point, water_mask_otsu


def test_compute_ndwi_positive_over_water_negative_over_land():
    # Water: high green, low NIR (NDWI > 0). Land/vegetation: low green, high NIR (NDWI < 0).
    green = np.array([[8000, 1000], [1000, 8000]], dtype=np.float64)
    nir = np.array([[1000, 8000], [8000, 1000]], dtype=np.float64)
    ndwi = compute_ndwi(green, nir)
    assert ndwi[0, 0] > 0
    assert ndwi[1, 1] > 0
    assert ndwi[0, 1] < 0
    assert ndwi[1, 0] < 0


def test_compute_ndwi_handles_zero_denominator():
    green = np.array([[0.0]])
    nir = np.array([[0.0]])
    ndwi = compute_ndwi(green, nir)
    assert ndwi[0, 0] == 0.0


def test_water_mask_otsu_separates_bimodal_ndwi():
    ndwi = np.concatenate([np.full(500, -0.3), np.full(500, 0.4)]).reshape(20, 50)
    valid_mask = np.ones_like(ndwi, dtype=bool)
    water, threshold = water_mask_otsu(ndwi, valid_mask)
    assert water[ndwi > 0].all()
    assert not water[ndwi < 0].any()
    assert -0.3 < threshold < 0.4


def test_water_mask_otsu_respects_cloud_mask():
    ndwi = np.full((10, 10), 0.5)  # would be "water" everywhere
    valid_mask = np.zeros((10, 10), dtype=bool)  # but everything is cloud-obscured
    water, _ = water_mask_otsu(ndwi, valid_mask)
    assert not water.any()


def test_polygon_nearest_point_picks_closest_water_body():
    mask = np.zeros((10, 10), dtype=bool)
    mask[1:3, 1:3] = True  # a small water body near the origin
    mask[7:9, 7:9] = True  # another one far away
    transform = from_origin(0, 10, 1, 1)  # 1 unit per pixel, origin at (0, 10)

    near_point = (1.5, 8.5)  # inside/near the first blob in map coords
    polygon = polygon_nearest_point(mask, transform, near_point)
    assert polygon is not None
    assert polygon.distance(Point(near_point)) < 2


def test_polygon_nearest_point_returns_none_for_empty_mask():
    mask = np.zeros((5, 5), dtype=bool)
    transform = from_origin(0, 5, 1, 1)
    assert polygon_nearest_point(mask, transform, (2, 2)) is None
