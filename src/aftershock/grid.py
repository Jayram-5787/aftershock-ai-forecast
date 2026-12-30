"""Square grid of cells around an epicentre, in a local flat projection (fine within ~200 km)."""

from __future__ import annotations

import numpy as np
import pandas as pd

KM_PER_DEG = 111.32
EARTH_R_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km; broadcasts over numpy arrays."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2, dtype=float) - np.asarray(lon1, dtype=float))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def to_xy(lat0: float, lon0: float, lat, lon):
    """Local east/north km offsets from (lat0, lon0)."""
    delta = np.asarray(lon, dtype=float) - lon0
    # Use the nearby copy across the date line. Keep in-range offsets unchanged
    # to avoid shifting points exactly on a cell edge through round-off.
    delta = np.where(np.abs(delta) > 180, (delta + 180) % 360 - 180, delta)
    x = delta * KM_PER_DEG * np.cos(np.radians(lat0))
    y = (np.asarray(lat, dtype=float) - lat0) * KM_PER_DEG
    return x, y


def make_grid(lat0: float, lon0: float, radius_km: float, cell_km: float) -> pd.DataFrame:
    """Cells whose centre lies within radius_km of the epicentre. ix, iy are integer indices."""
    if radius_km <= 0 or cell_km <= 0:
        raise ValueError("radius_km and cell_km must be positive")
    n = int(np.ceil(radius_km / cell_km))
    idx = np.arange(-n, n)
    ix, iy = np.meshgrid(idx, idx)
    ix, iy = ix.ravel(), iy.ravel()
    x, y = (ix + 0.5) * cell_km, (iy + 0.5) * cell_km
    keep = np.hypot(x, y) <= radius_km
    ix, iy, x, y = ix[keep], iy[keep], x[keep], y[keep]
    lat = lat0 + y / KM_PER_DEG
    lon = lon0 + x / (KM_PER_DEG * np.cos(np.radians(lat0)))
    lon = np.where(np.abs(lon) > 180, (lon + 180) % 360 - 180, lon)
    return pd.DataFrame({"ix": ix, "iy": iy, "x_km": x, "y_km": y, "lat": lat, "lon": lon})


def cell_index(lat0, lon0, lat, lon, cell_km):
    """Integer (ix, iy) of the cell containing each point."""
    x, y = to_xy(lat0, lon0, lat, lon)
    return np.floor(x / cell_km).astype(int), np.floor(y / cell_km).astype(int)
