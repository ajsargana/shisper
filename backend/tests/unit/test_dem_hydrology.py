import numpy as np

from app.plugins.dem_hydrology.core import (
    delineate_watershed,
    extract_stream_network,
    flow_accumulation,
    flow_direction_d8,
    slope_aspect,
    snap_to_stream,
)


def test_slope_on_uniform_ramp_matches_expected_angle():
    # Elevation decreases 1m per 10m cell to the east -> constant slope of atan(0.1).
    cols = np.arange(20) * -1.0
    dem = np.tile(cols, (20, 1)) + 100.0
    slope_deg, aspect_deg = slope_aspect(dem, cell_size_m=10.0)

    expected_deg = np.degrees(np.arctan(0.1))
    interior = slope_deg[3:-3, 3:-3]
    assert np.allclose(interior, expected_deg, atol=0.05)

    # Descending to the east -> aspect should point east (~90 degrees).
    interior_aspect = aspect_deg[3:-3, 3:-3]
    assert np.allclose(interior_aspect, 90.0, atol=1.0)


def test_flow_direction_points_downhill_on_ramp():
    cols = np.arange(15) * -1.0
    dem = np.tile(cols, (15, 1)) + 50.0
    flow_dir = flow_direction_d8(dem)

    # Every interior cell should flow east (code 1); the last column has no
    # lower neighbor to its east so it gets 0 (no outflow / DEM edge).
    interior = flow_dir[1:-1, 1:-2]
    assert np.all(interior == 1)
    assert np.all(flow_dir[1:-1, -1] == 0)


def test_flow_accumulation_increases_downstream_on_ramp():
    cols = np.arange(10) * -1.0
    dem = np.tile(cols, (10, 1)) + 20.0
    flow_dir = flow_direction_d8(dem)
    accum = flow_accumulation(dem, flow_dir)

    row = accum[5]
    # Accumulation should be non-decreasing heading east (downstream) and the
    # final (lowest, outlet) column should have collected the whole row.
    assert np.all(np.diff(row) >= 0)
    assert row[-1] == 10.0


def test_delineate_watershed_reverse_bfs():
    # 3x3 grid where every cell flows toward the center (4,4)->... simplified:
    # a 3x3 grid, all 8 neighbors flow directly into the center cell (1,1).
    flow_dir = np.zeros((3, 3), dtype=np.uint8)
    code_for_offset = {
        (0, 1): 1, (1, 1): 2, (1, 0): 4, (1, -1): 8,
        (0, -1): 16, (-1, -1): 32, (-1, 0): 64, (-1, 1): 128,
    }
    for r in range(3):
        for c in range(3):
            if (r, c) == (1, 1):
                continue
            dr, dc = 1 - r, 1 - c
            flow_dir[r, c] = code_for_offset[(dr, dc)]

    mask = delineate_watershed(flow_dir, pour_point_rc=(1, 1))
    assert mask.all()  # every cell drains into the center


def test_extract_stream_network_thresholds_and_thins():
    accum = np.ones((20, 20))
    accum[10, :] = 50  # one high-accumulation row simulating a channel
    mask = extract_stream_network(accum, threshold_cells=10)
    assert mask[10].any()
    assert not mask[0].any()


def test_snap_to_stream_finds_nearby_high_accumulation_cell():
    accum = np.ones((30, 30))
    accum[15, 18] = 500  # the "real" channel is a few pixels away from the guess
    snapped = snap_to_stream(accum, approx_rc=(15, 15), search_radius_px=10)
    assert snapped == (15, 18)
