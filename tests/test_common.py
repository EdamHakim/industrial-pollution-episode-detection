import runpy
from pathlib import Path

from common import cell_id, dem_tiles, era5_cell, haversine_km


def test_haversine_known_distance():
    assert abs(haversine_km(33.8769, 10.1033, 33.734, 9.919) - 23.4) < 0.5  # Gabès coast to Gabès–Matmata airport
    assert haversine_km(10.0, 10.0, 10.0, 10.0) == 0


def test_era5_cell_rounds_to_quarter_degree():
    assert era5_cell(33.915, 10.103) == (34.0, 10.0)
    assert era5_cell(-12.13, -77.04) == (-12.25, -77.0)


def test_cell_id_signs():
    assert cell_id(34.0, 10.0) == "N34.00_E010.00"
    assert cell_id(-12.25, -77.0) == "S12.25_W077.00"


def test_dem_tiles_cover_place_and_negative_coords():
    t = dem_tiles(33.9, 10.1)
    assert "Copernicus_DSM_COG_30_N33_00_E010_00_DEM" in t
    assert "Copernicus_DSM_COG_30_N34_00_E010_00_DEM" in t  # 33.9 + 0.5 crosses into the N34 tile
    w = dem_tiles(40.2, -0.2)
    assert "Copernicus_DSM_COG_30_N40_00_W001_00_DEM" in w and "Copernicus_DSM_COG_30_N40_00_E000_00_DEM" in w


def test_data_root_comes_from_env_else_repo_data(monkeypatch, tmp_path):
    path = Path(__file__).parents[1] / "scripts/common.py"
    monkeypatch.delenv("POLLUTION_DATA", raising=False)
    assert runpy.run_path(str(path))["DATA"] == path.parents[1] / "data"
    monkeypatch.setenv("POLLUTION_DATA", str(tmp_path))
    assert runpy.run_path(str(path))["DATA"] == tmp_path
