import fetch_files
import pandas as pd

from fetch_files import pick_ghcnh


def test_pick_ghcnh_skips_stations_without_a_file_that_year():
    cand = pd.DataFrame({"place_id": ["p"] * 3, "ghcn_id": ["A", "B", "C"], "dist_km": [5.0, 10.0, 20.0]})
    present = {("A", 2018), ("B", 2018), ("C", 2018), ("B", 2025), ("C", 2025)}  # A closed before 2025
    out = pick_ghcnh(cand, present, [2018, 2025])
    assert out[out.year == 2018].ghcn_id.tolist() == ["A", "B"]
    assert out[out.year == 2025].ghcn_id.tolist() == ["B", "C"]
    assert out["rank"].tolist() == [1, 2, 1, 2]


def test_nei_covers_every_year_2017_to_2023():
    assert [dest.name[:4] for _, dest in fetch_files.jobs("nei")] == [str(y) for y in range(2017, 2024)]
