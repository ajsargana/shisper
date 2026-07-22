import h5py
import numpy as np
import pytest

from app.ingestion.smap import _nearest_soil_moisture


def _write_fixture(path, lat_grid, lon_grid, soil_moisture_grid, group_name="Soil_Moisture_Retrieval_Data_AM"):
    """Matches the real SMAP SPL3SMP_E structure verified live: soil_moisture,
    latitude, and longitude are all full 2D arrays of the same shape
    (EASE-Grid 2.0 is an equal-area projection, not a regular lat/lon grid)."""
    with h5py.File(path, "w") as f:
        grp = f.create_group(group_name)
        grp.create_dataset("latitude", data=np.array(lat_grid, dtype=np.float32))
        grp.create_dataset("longitude", data=np.array(lon_grid, dtype=np.float32))
        grp.create_dataset("soil_moisture", data=np.array(soil_moisture_grid, dtype=np.float32))


def test_nearest_soil_moisture_finds_closest_cell_in_2d_grid(tmp_path):
    path = tmp_path / "fixture.h5"
    lat_grid = [[35.2, 35.2, 35.2], [35.0, 35.0, 35.0], [34.8, 34.8, 34.8]]
    lon_grid = [[72.9, 73.0, 73.1], [72.9, 73.0, 73.1], [72.9, 73.0, 73.1]]
    sm_grid = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    _write_fixture(path, lat_grid, lon_grid, sm_grid)

    with h5py.File(path, "r") as f:
        value = _nearest_soil_moisture(f["Soil_Moisture_Retrieval_Data_AM"], lat=35.0, lon=73.0, soil_moisture_key="soil_moisture")
    assert value == pytest.approx(0.5)


def test_nearest_soil_moisture_returns_none_for_fill_value(tmp_path):
    path = tmp_path / "fixture.h5"
    lat_grid = [[35.0]]
    lon_grid = [[73.0]]
    sm_grid = [[-9999.0]]
    _write_fixture(path, lat_grid, lon_grid, sm_grid)

    with h5py.File(path, "r") as f:
        value = _nearest_soil_moisture(f["Soil_Moisture_Retrieval_Data_AM"], lat=35.0, lon=73.0, soil_moisture_key="soil_moisture")
    assert value is None


def test_nearest_soil_moisture_returns_real_zero_not_none(tmp_path):
    path = tmp_path / "fixture.h5"
    lat_grid = [[35.0]]
    lon_grid = [[73.0]]
    sm_grid = [[0.0]]
    _write_fixture(path, lat_grid, lon_grid, sm_grid)

    with h5py.File(path, "r") as f:
        value = _nearest_soil_moisture(f["Soil_Moisture_Retrieval_Data_AM"], lat=35.0, lon=73.0, soil_moisture_key="soil_moisture")
    assert value == 0.0
