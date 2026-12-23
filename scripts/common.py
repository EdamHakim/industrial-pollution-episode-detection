"""Shared paths and the pause switch for the download scripts."""
import math
import os
from pathlib import Path

DATA = Path(os.environ.get("POLLUTION_DATA", Path(__file__).resolve().parents[1] / "data"))
STOP = DATA / "_downloads" / "STOP"  # create this file to pause; delete it and re-run to resume


def stopped() -> bool:
    return STOP.exists()


def era5_cell(lat: float, lon: float) -> tuple[float, float]:
    """Nearest ERA5 0.25° grid point."""
    return round(lat * 4) / 4, round(lon * 4) / 4


def cell_id(lat: float, lon: float) -> str:
    return f"{'N' if lat >= 0 else 'S'}{abs(lat):05.2f}_{'E' if lon >= 0 else 'W'}{abs(lon):06.2f}"


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km; works on floats or broadcastable numpy arrays."""
    import numpy as np
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def dem_tiles(lat: float, lon: float, radius_deg: float = 0.5) -> set[str]:
    """Copernicus DEM 1° tile names covering ±radius_deg (lat) around a place, widened in lon by 1/cos(lat)."""
    rlon = min(radius_deg / max(math.cos(math.radians(lat)), 0.1), 3.0)
    tiles = set()
    for la in range(math.floor(lat - radius_deg), math.floor(lat + radius_deg) + 1):
        for lo in range(math.floor(lon - rlon), math.floor(lon + rlon) + 1):
            ns, ew = ("N" if la >= 0 else "S"), ("E" if lo >= 0 else "W")
            tiles.add(f"Copernicus_DSM_COG_30_{ns}{abs(la):02d}_00_{ew}{abs(lo):03d}_00_DEM")
    return tiles
