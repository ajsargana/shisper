import h5py
import numpy as np
import pytest

from app.ingestion.gpm_imerg import _extract_precip_mm


def _write_fixture(path, lon_vals, lat_vals, precip_grid, fill_value=-9999.9):
    """Builds a minimal file matching the real GPM IMERG structure verified
    live: precipitation dataset shaped (time, lon, lat), plus 1D lon/lat
    coordinate arrays."""
    with h5py.File(path, "w") as f:
        f.create_dataset("lon", data=np.array(lon_vals, dtype=np.float32))
        f.create_dataset("lat", data=np.array(lat_vals, dtype=np.float64))
        precip = f.create_dataset(
            "precipitation", data=precip_grid.reshape(1, *precip_grid.shape), dtype=np.float32
        )
        precip.attrs["_FillValue"] = np.array([fill_value], dtype=np.float32)


def test_extract_precip_mm_finds_nearest_grid_cell(tmp_path):
    path = tmp_path / "fixture.h5"
    lon_vals = [72.9, 73.0, 73.1, 73.2]
    lat_vals = [34.8, 34.9, 35.0, 35.1]
    grid = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]
    )  # indexed [lon_idx, lat_idx]
    _write_fixture(path, lon_vals, lat_vals, grid)

    value = _extract_precip_mm(path, lat=35.0, lon=73.1)
    # lon=73.1 -> lon_idx=2, lat=35.0 -> lat_idx=2 -> grid[2, 2] = 11.0
    assert value == pytest.approx(11.0)


def test_extract_precip_mm_returns_none_for_fill_value(tmp_path):
    path = tmp_path / "fixture.h5"
    lon_vals = [73.0]
    lat_vals = [35.0]
    grid = np.array([[-9999.9]])
    _write_fixture(path, lon_vals, lat_vals, grid)

    value = _extract_precip_mm(path, lat=35.0, lon=73.0)
    assert value is None


def test_extract_precip_mm_returns_real_zero_not_none(tmp_path):
    path = tmp_path / "fixture.h5"
    lon_vals = [73.0]
    lat_vals = [35.0]
    grid = np.array([[0.0]])
    _write_fixture(path, lon_vals, lat_vals, grid)

    value = _extract_precip_mm(path, lat=35.0, lon=73.0)
    assert value == 0.0
