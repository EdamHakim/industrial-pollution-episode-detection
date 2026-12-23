"""Resumable ERA5 hourly time series (CDS 'reanalysis-era5-single-levels-timeseries') per 0.25° cell.

Usage:  uv run python scripts/fetch_era5.py [--halo 0] [--limit N] [--cells FILE]
        --cells = only the cells listed in a csv with lat,lon columns, in file order (to download in batches).
        --halo 0 = the place's own cell (point series); --halo 1 = 3x3 patch around it (halo-0 cells are hard-linked, not downloaded again).
Pause:  create <DATA>/_downloads/STOP (workers finish their current cell) or kill the process.
Resume: delete STOP and run the same command; finished cells are skipped, interrupted ones restart.
Needs ~/.cdsapirc (CDS API key) and the ERA5 licence accepted on the CDS website.
"""
import argparse
import os
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cdsapi
import pandas as pd

from common import DATA, cell_id, era5_cell, stopped

DATASET = "reanalysis-era5-single-levels-timeseries"
VARIABLES = ["100m_u_component_of_wind", "100m_v_component_of_wind", "10m_u_component_of_wind", "10m_v_component_of_wind",
             "boundary_layer_height", "2m_temperature", "2m_dewpoint_temperature", "total_cloud_cover",
             "total_precipitation", "surface_pressure", "surface_sensible_heat_flux"]
DATES = "2017-12-30/2025-12-31"  # two days of history before the first 2018 label hour
local = threading.local()


def cells(halo: int) -> list[tuple[float, float]]:
    p = pd.read_csv(DATA / "places/places.csv")
    out = set()
    for lat, lon in {era5_cell(a, b) for a, b in zip(p.lat, p.lon)}:
        for i in range(-halo, halo + 1):
            for j in range(-halo, halo + 1):
                out.add((lat + 0.25 * i, lon + 0.25 * j))
    return sorted(out)


def read_cells(path) -> list[tuple[float, float]]:
    c = pd.read_csv(path)
    return list(zip(c.lat.astype(float), c.lon.astype(float)))


def fetch_cell(lat: float, lon: float, outdir: Path) -> str:
    dest = outdir / f"{cell_id(lat, lon)}.nc"
    if dest.exists():
        return "skip"
    have = DATA / "weather/ERA5_ts/halo0" / dest.name   # same request, already downloaded as a point series
    if outdir.name != "halo0" and have.exists():
        os.link(have, dest)                            # hard link: no copy, no extra disk space
        return "linked"
    if stopped():
        return "paused"
    if not hasattr(local, "client"):
        local.client = cdsapi.Client(quiet=True, progress=False)
    part = dest.with_name(dest.name + ".part")
    req = {"variable": VARIABLES, "area": [lat, lon, lat, lon], "date": [DATES], "data_format": "netcdf"}
    for attempt in range(3):
        try:
            local.client.retrieve(DATASET, req, str(part))
            break
        except Exception as e:  # network or CDS queue errors: retry, then leave for the next run
            print(f"retry {attempt + 1} {dest.name}: {e}", flush=True)
            time.sleep(30 * (attempt + 1))
    else:
        return "failed"
    if zipfile.is_zipfile(part):  # CDS wraps the netCDF in a zip
        with zipfile.ZipFile(part) as z:
            nc = [n for n in z.namelist() if n.endswith(".nc")]
            assert len(nc) == 1, z.namelist()
            dest.write_bytes(z.read(nc[0]))
        part.unlink()
    else:
        part.replace(dest)
    return "done"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1, help="CDS rejects more than 1 queued request for this dataset")
    ap.add_argument("--halo", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N cells (for testing)")
    ap.add_argument("--cells", help="csv with lat,lon columns: only these cells, in file order")
    a = ap.parse_args()
    outdir = DATA / "weather/ERA5_ts" / f"halo{a.halo}"
    outdir.mkdir(parents=True, exist_ok=True)
    todo = (read_cells(a.cells) if a.cells else cells(a.halo))[: a.limit or None]
    print(f"{len(todo)} cells, {sum((outdir / f'{cell_id(*c)}.nc').exists() for c in todo)} already present", flush=True)
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(lambda c: fetch_cell(*c, outdir), todo), 1):
            counts[r] = counts.get(r, 0) + 1
            if r != "skip" and (r != "paused" or counts[r] == 1):
                print(f"{i}/{len(todo)} {counts}", flush=True)
    print("finished", counts, flush=True)


if __name__ == "__main__":
    main()
