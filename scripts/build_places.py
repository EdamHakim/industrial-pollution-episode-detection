"""Build places/places.csv: every station (EPA, EEA, NAPS) plus the Gabès OSM place nodes.

shortcut: EPA uses monitor metadata (Last Sample Date >= 2018), a superset of sites with hourly data;
filter on the hourly files when building labels.
"""
import json

import pandas as pd

from common import DATA, cell_id, era5_cell


def epa() -> pd.DataFrame:
    m = pd.read_csv(DATA / "stations/EPA_AQS/aqs_monitors.csv", low_memory=False)
    m = m[m["Parameter Code"] == 42401]
    last = pd.to_datetime(m["Last Sample Date"], errors="coerce")
    m = m[(last >= "2018-01-01") | last.isna()].drop_duplicates(["State Code", "County Code", "Site Number"])
    pid = "EPA_" + m["State Code"].astype(str) + "-" + m["County Code"].astype(str) + "-" + m["Site Number"].astype(str)
    return pd.DataFrame({"place_id": pid, "network": "EPA", "name": m["Local Site Name"], "lat": m.Latitude, "lon": m.Longitude})


def eea() -> pd.DataFrame:
    s = pd.read_csv(DATA / "stations/EEA_AQ/industrial_SO2_sampling_points.csv")
    s["file"] = s.Countrycode + "_" + s.SamplingPoint.str.replace(r"[^\w.\-]", "_", regex=True)
    have = {p.stem for p in (DATA / "stations/EEA_AQ/parquet").glob("*.parquet")}
    s = s[s.file.isin(have)]
    return pd.DataFrame({"place_id": "EEA_" + s.file, "network": "EEA", "name": s.AirQualityStation, "lat": s.Latitude, "lon": s.Longitude})


def naps() -> pd.DataFrame:
    rows = []
    for f in sorted((DATA / "stations/NAPS").glob("SO2_*.csv")):
        d = pd.read_csv(f, skiprows=7, usecols=[1, 2, 4, 5], encoding="utf-8-sig", low_memory=False)
        d.columns = ["id", "name", "lat", "lon"]
        rows.append(d.drop_duplicates("id"))
    d = pd.concat(rows).drop_duplicates("id", keep="last")
    return pd.DataFrame({"place_id": "NAPS_" + d.id.astype(str), "network": "NAPS", "name": d.name, "lat": d.lat, "lon": d.lon})


def gabes() -> pd.DataFrame:
    el = json.loads((DATA / "osm/gabes_admin_places_industrial.json").read_text(encoding="utf-8"))["elements"]
    nodes = [e for e in el if e["type"] == "node" and "place" in e.get("tags", {})]
    p = pd.DataFrame({"place_id": [f"GABES_{e['id']}" for e in nodes], "network": "GABES",
                      "name": [e["tags"].get("name:fr", e["tags"].get("name")) for e in nodes],
                      "lat": [e["lat"] for e in nodes], "lon": [e["lon"] for e in nodes]})
    # Chatt Essalem (press name) = OSM Chott Sidi Abdesselam, a boundary relation with no place node: centroid of its outer ways
    rel = next(e for e in el if e["type"] == "relation" and e["id"] == 7145397)
    pts = [g for m in rel["members"] if m["role"] == "outer" for g in m["geometry"]]
    chatt = {"place_id": "GABES_chatt_essalem", "network": "GABES", "name": "Chatt Essalem",
             "lat": sum(g["lat"] for g in pts) / len(pts), "lon": sum(g["lon"] for g in pts) / len(pts)}
    return pd.concat([p, pd.DataFrame([chatt])], ignore_index=True)


def main() -> None:
    p = pd.concat([epa(), eea(), naps(), gabes()], ignore_index=True)
    p[["lat", "lon"]] = p[["lat", "lon"]].astype(float)
    p = p.dropna(subset=["lat", "lon"]).drop_duplicates("place_id")
    assert p.lat.between(-90, 90).all() and p.lon.between(-180, 180).all()
    p["era5_cell"] = [cell_id(*era5_cell(a, b)) for a, b in zip(p.lat, p.lon)]
    out = DATA / "places" / "places.csv"
    out.parent.mkdir(exist_ok=True)
    p.to_csv(out, index=False)
    print(p.network.value_counts().to_string(), f"\n{len(p)} places, {p.era5_cell.nunique()} ERA5 cells -> {out}")


if __name__ == "__main__":
    main()
