"""Resumable file downloads: NEI, NPRI, EDGAR sector grids, Copernicus DEM tiles, NASA MSVOLSO2L4,
GHCNh hourly station weather (airport wind) near each place.

Usage:  uv run python scripts/fetch_files.py nei npri edgar dem msvol ghcnh [--workers=6]
Pause:  create <DATA>/_downloads/STOP (or kill the process). Resume: delete STOP and run the same command.
Each file downloads to <name>.part with curl -C - (byte-range resume), then is renamed; finished files are skipped.
"""
import gzip
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, dem_tiles, haversine_km, stopped

EDGAR = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/EDGAR/datasets/v81_FT2022_AP_new/SO2"
EDGAR_SECTORS = ["AWB", "CHE", "ENE", "FOO_PAP", "IND", "IRO", "NFE", "NMM", "PRO_FFF", "RCO", "REF_TRF", "SWD_INC",
                 "TNR_Aviation_CDS", "TNR_Aviation_CRS", "TNR_Aviation_LTO", "TNR_Aviation_SPS", "TNR_Other", "TNR_Ship", "TRO"]
NPRI = ("https://data-donnees.ec.gc.ca/api/file?path=/substances/plansreports/reporting-facilities-pollutant-release-and-transfer-data/"
        "bulk-data-files-for-all-years-releases-disposals-transfers-and-facility-locations/")
DEM = "https://copernicus-dem-90m.s3.amazonaws.com"
MSVOL = "https://measures.gesdisc.eosdis.nasa.gov/data/SO2/MSVOLSO2L4.4/MSVOLSO2L4_v04-00-2026m0513.txt"
GHCNH_YEARS = range(2018, 2026)
GHCNH = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly"  # replaced ISD (which stops 2025-08-24)


def jobs(group: str) -> list[tuple[str, Path]]:
    if group == "nei":
        return [(f"https://gaftp.epa.gov/air/nei/nei_facility_summaries/{y}_NEI_Facility_summary.zip",
                 DATA / f"sites/NEI/{y}_NEI_Facility_summary.zip") for y in range(2017, 2024)]
    if group == "npri":
        return [(NPRI + f, DATA / "sites/NPRI" / f) for f in
                ("NPRI-INRP_ReleasesRejets_1993-present.csv", "NPRI-INRP_GeolocationsGeolocalisation_1993-present.csv")]
    if group == "edgar":
        return [(f"{EDGAR}/{s}/emi_nc/v8.1_FT2022_AP_SO2_{y}_{s}_emi_nc.zip", DATA / f"emissions/EDGAR/sectors/{s}/v8.1_FT2022_AP_SO2_{y}_{s}_emi_nc.zip")
                for s in EDGAR_SECTORS for y in range(2018, 2023)]
    if group == "dem":
        tl = DATA / "geo/dem_glo90/tileList.txt"
        fetch(f"{DEM}/tileList.txt", tl)
        exist = set(tl.read_text().split())  # ocean-only tiles do not exist
        p = pd.read_csv(DATA / "places/places.csv")
        names = sorted(set().union(*(dem_tiles(a, b) for a, b in zip(p.lat, p.lon))) & exist)
        return [(f"{DEM}/{n}/{n}.tif", DATA / f"geo/dem_glo90/{n}.tif") for n in names]
    if group == "msvol":
        return [(MSVOL, DATA / "emissions/MSVOLSO2L4" / MSVOL.rsplit("/", 1)[1])]
    if group == "ghcnh":
        # parquet is ~12x smaller than the psv text files
        return [(f"{GHCNH}/access/by-year/{y}/parquet/GHCNh_{sid}_{y}.parquet", DATA / f"weather/GHCNh/{y}/GHCNh_{sid}_{y}.parquet")
                for sid in ghcnh_stations() for y in GHCNH_YEARS]
    raise SystemExit(f"unknown group {group}")


def ghcnh_stations(k: int = 6, max_km: float = 30.0) -> list[str]:
    """Candidates: the k nearest GHCNh stations within max_km of each place; writes places/place_ghcnh.csv.
    Many listed stations have no file in a given year, so 6 candidates are tried and pick_ghcnh keeps the 2 nearest present."""
    sl = DATA / "weather/GHCNh/ghcnh-station-list.csv"
    fetch(f"{GHCNH}/doc/ghcnh-station-list.csv", sl)
    s = pd.read_csv(sl, usecols=["GHCN_ID", "LATITUDE", "LONGITUDE", "NAME", "ICAO"])
    p = pd.read_csv(DATA / "places/places.csv")
    d = haversine_km(p.lat.to_numpy(float)[:, None], p.lon.to_numpy(float)[:, None],
                     s.LATITUDE.to_numpy(float)[None], s.LONGITUDE.to_numpy(float)[None])
    rows = []
    for r, order in enumerate(np.argsort(d, axis=1)[:, :k]):
        for rank, j in enumerate(order, 1):
            if d[r, j] <= max_km:
                rows.append((p.place_id[r], s.GHCN_ID[j], s.NAME[j], s.ICAO[j], round(float(d[r, j]), 2), rank))
    m = pd.DataFrame(rows, columns=["place_id", "ghcn_id", "station_name", "icao", "dist_km", "rank"])
    m.to_csv(DATA / "places/place_ghcnh.csv", index=False)
    return sorted(m.ghcn_id.unique())


def pick_ghcnh(cand: pd.DataFrame, present: set[tuple[str, int]], years, n: int = 2) -> pd.DataFrame:
    """Per place and year, the n nearest candidate stations that have a file that year."""
    rows = [(r.place_id, y, r.ghcn_id, r.dist_km) for y in years for r in cand.itertuples() if (r.ghcn_id, y) in present]
    out = pd.DataFrame(rows, columns=["place_id", "year", "ghcn_id", "dist_km"]).sort_values(["place_id", "year", "dist_km"])
    out["rank"] = out.groupby(["place_id", "year"]).cumcount() + 1
    return out[out["rank"] <= n].reset_index(drop=True)


def write_ghcnh_pick() -> None:
    cand = pd.read_csv(DATA / "places/place_ghcnh.csv")
    present = {(p.name.split("_")[1], int(p.parent.name)) for p in (DATA / "weather/GHCNh").glob("*/GHCNh_*.parquet")}
    pick = pick_ghcnh(cand, present, GHCNH_YEARS)
    pick.to_csv(DATA / "places/place_ghcnh_year.csv", index=False)
    print(f"[ghcnh] place_ghcnh_year.csv: {pick.place_id.nunique()} places with a station in some year", flush=True)


def earthdata_args() -> list[str]:
    netrc = next((p for p in (Path.home() / ".netrc", Path.home() / "_netrc") if p.exists()), None)
    if netrc is None:
        raise RuntimeError("MSVOLSO2L4 needs a NASA Earthdata login: create ~/.netrc with "
                           "'machine urs.earthdata.nasa.gov login <user> password <pass>' and approve the GES DISC app")
    cookies = str(DATA / "_downloads/earthdata_cookies.txt")
    return ["--netrc-file", str(netrc), "-b", cookies, "-c", cookies]


def fetch(url: str, dest: Path) -> bool:
    """Download url to dest (resumable). dest ending in .gz for a plain url = gzip after download.
    A 404 leaves a <dest>.missing marker so later runs skip it."""
    missing = dest.with_name(dest.name + ".missing")
    if dest.exists():
        return True
    if missing.exists():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    extra = earthdata_args() if "gesdisc" in url else []
    for _ in range(20):  # servers that drop the connection: each attempt resumes from the .part size
        r = subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "3", "--retry-delay", "10", "-w", "%{http_code}",
                            "--speed-limit", "1000", "--speed-time", "120",  # a stalled transfer exits 28 and is resumed
                            "-C", "-", "-o", str(part), *extra, url], capture_output=True, text=True)
        if r.returncode not in (18, 28, 56) or stopped():  # 18 partial, 28 timeout, 56 connection reset
            break
    if r.returncode == 0:
        head = part.read_bytes()[:200].lstrip().lower()
        if head.startswith((b"<!doctype html", b"<html")):  # a landing page, not the file
            part.unlink()
            print(f"FAILED (got an HTML page) {url}", flush=True)
            return False
        if dest.suffix == ".gz" and not url.endswith(".gz"):
            with open(part, "rb") as src, gzip.open(dest.with_name(dest.name + ".tmp"), "wb") as out:
                shutil.copyfileobj(src, out)
            dest.with_name(dest.name + ".tmp").replace(dest)
            part.unlink()
        else:
            part.replace(dest)
        return True
    if r.stdout.strip().endswith("404"):
        part.unlink(missing_ok=True)
        missing.touch()
        return False
    print(f"FAILED ({r.returncode}, HTTP {r.stdout.strip()}) {url} {r.stderr.strip()}", flush=True)
    return False


def main(groups: list[str], workers: int) -> None:
    for g in groups:
        todo = jobs(g)
        n = len(todo)

        def one(job: tuple[str, Path]) -> bool | None:
            if stopped():
                return None
            try:
                return fetch(*job)
            except RuntimeError as e:  # missing credentials: report once per file, keep going
                print(e, flush=True)
                return False

        done = tried = 0
        with ThreadPoolExecutor(workers) as ex:  # each job writes its own file, so workers never collide
            for ok in ex.map(one, todo):
                tried += 1
                done += bool(ok)
                if tried % 100 == 0 or tried == n:
                    print(f"[{g}] {tried}/{n} tried, {done} present", flush=True)
        if stopped():
            print("STOP file found: paused", flush=True)
            return
        print(f"[{g}] finished: {done}/{n} present", flush=True)
        if g == "ghcnh":
            write_ghcnh_pick()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--workers=")]
    w = next((int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--workers=")), 1)
    main(args or ["nei", "npri", "edgar", "dem", "msvol", "ghcnh"], w)
