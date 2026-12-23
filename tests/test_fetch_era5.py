from fetch_era5 import read_cells


def test_read_cells_keeps_file_order(tmp_path):
    f = tmp_path / "cells.csv"
    f.write_text("lat,lon\n45.25,-80.5\n-33.75,151.0\n10.0,5.25\n")
    assert read_cells(f) == [(45.25, -80.5), (-33.75, 151.0), (10.0, 5.25)]
