"""Per-cell features (data before T0 only) and labels (events after T0 only)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from .config import Settings
from .grid import cell_index, haversine_km, make_grid

FEATURES = [
    "log_dist_epi",  # log10(1 + km to the epicentre)
    "log_early_count",  # log10(1 + aftershocks within near_km between mainshock and T0)
    "log_early_nearest",  # log10(1 + km to the nearest early aftershock)
    "log_bg_count",  # log10(1 + events within near_km in the years before the mainshock)
    "mainshock_mag",
    "mainshock_depth",
]


@dataclass(frozen=True)
class Mainshock:
    id: str
    time: pd.Timestamp
    lat: float
    lon: float
    depth: float
    mag: float
    place: str = ""


def prep_events(events: pd.DataFrame) -> pd.DataFrame:
    """Parse times as UTC and drop rows without a location or magnitude."""
    ev = events.copy()
    ev["time"] = pd.to_datetime(ev["time"], utc=True, format="mixed")
    return ev.dropna(subset=["latitude", "longitude", "mag"])


def _count_and_nearest(cells: pd.DataFrame, pts: pd.DataFrame, near_km: float, far: float):
    if pts.empty:
        return np.zeros(len(cells)), np.full(len(cells), far)
    d = haversine_km(
        cells["lat"].to_numpy()[:, None],
        cells["lon"].to_numpy()[:, None],
        pts["latitude"].to_numpy()[None, :],
        pts["longitude"].to_numpy()[None, :],
    )
    return (d <= near_km).sum(axis=1), np.minimum(d.min(axis=1), far)


def build_cells(ms: Mainshock, events: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """One row per cell: features from data before T0, label from (T0, T0 + window]."""
    cells = make_grid(ms.lat, ms.lon, s.radius_km, s.cell_km)
    ev = prep_events(events)
    ev = ev[ev["id"] != ms.id]
    t0 = ms.time + timedelta(hours=s.t0_hours)
    t_end = t0 + timedelta(days=s.window_days)
    t_bg = ms.time - timedelta(days=365.25 * s.background_years)

    early = ev[(ev["time"] > ms.time) & (ev["time"] <= t0)]
    bg = ev[(ev["time"] >= t_bg) & (ev["time"] < ms.time)]
    far = 2 * s.radius_km
    e_cnt, e_near = _count_and_nearest(cells, early, s.near_km, far)
    b_cnt, _ = _count_and_nearest(cells, bg, s.near_km, far)
    dist = haversine_km(ms.lat, ms.lon, cells["lat"].to_numpy(), cells["lon"].to_numpy())

    cells["event_id"] = ms.id
    cells["log_dist_epi"] = np.log10(1 + dist)
    cells["log_early_count"] = np.log10(1 + e_cnt)
    cells["log_early_nearest"] = np.log10(1 + e_near)
    cells["log_bg_count"] = np.log10(1 + b_cnt)
    cells["mainshock_mag"] = ms.mag
    cells["mainshock_depth"] = ms.depth

    after = ev[(ev["time"] > t0) & (ev["time"] <= t_end) & (ev["mag"] >= s.label_mag)]
    hit: set[tuple[int, int]] = set()
    if not after.empty:
        ix, iy = cell_index(ms.lat, ms.lon, after["latitude"], after["longitude"], s.cell_km)
        hit = set(zip(ix.tolist(), iy.tolist(), strict=True))
    cells["label"] = [int((a, b) in hit) for a, b in zip(cells["ix"], cells["iy"], strict=True)]
    return cells
