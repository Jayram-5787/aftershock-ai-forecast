"""Mainshock list, per-sequence catalogue download, and event-grouped split."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from math import isfinite

import httpx
import numpy as np
import pandas as pd

from .config import Settings
from .features import Mainshock
from .grid import haversine_km
from .ingest.comcat import BASE, ComCat


def fetch_mainshocks(cc: ComCat, s: Settings) -> pd.DataFrame:
    """Shallow M >= mainshock_min_mag earthquakes between start_year and end_year."""
    df = cc.events(
        datetime(s.start_year, 1, 1),
        datetime(s.end_year, 12, 31, 23, 59, 59, 999000),
        minmagnitude=s.mainshock_min_mag,
        maxdepth=s.mainshock_max_depth_km,
        eventtype="earthquake",
    )
    df["time"] = pd.to_datetime(df["time"], utc=True, format="mixed")
    return df.reset_index(drop=True)


def to_mainshock(row) -> Mainshock:
    return Mainshock(
        id=str(row["id"]),
        time=pd.Timestamp(row["time"]),
        lat=float(row["latitude"]),
        lon=float(row["longitude"]),
        depth=float(row["depth"]),
        mag=float(row["mag"]),
        place=str(row.get("place", "")),
    )


def fetch_sequence(cc: ComCat, ms: Mainshock, s: Settings, until: pd.Timestamp | None = None):
    """All catalogue events within radius + 20 km, from background_years before to T0 + window."""
    start = ms.time - timedelta(days=365.25 * s.background_years)
    end = ms.time + timedelta(hours=s.t0_hours) + timedelta(days=s.window_days)
    if until is not None:
        end = min(end, until)
    return cc.events(
        start.to_pydatetime().replace(tzinfo=None),
        end.to_pydatetime().replace(tzinfo=None),
        latitude=ms.lat,
        longitude=ms.lon,
        maxradiuskm=s.radius_km + 20,
        minmagnitude=s.catalog_min_mag,
    )


def fetch_event(event_id: str, client: httpx.Client | None = None) -> Mainshock:
    """Look up one ComCat event by id. Raises LookupError if it does not exist."""
    if client is None:
        with httpx.Client(timeout=30, follow_redirects=True) as owned:
            return fetch_event(event_id, owned)
    r = client.get(f"{BASE}/query", params={"eventid": event_id, "format": "geojson"})
    if r.status_code in (204, 400, 404):
        raise LookupError(f"No USGS event with ID {event_id}")
    r.raise_for_status()
    try:
        f = r.json()
        lon, lat, depth = map(float, f["geometry"]["coordinates"])
        properties = f["properties"]
        when = pd.Timestamp(properties["time"], unit="ms", tz=UTC)
        mag = properties["mag"]
        place = properties.get("place") or ""
        if pd.isna(when) or not all(isfinite(n) for n in (lon, lat, depth)):
            raise ValueError("Missing event time or location")
        if abs(lat) > 90 or abs(lon) > 180 or (mag is not None and not isfinite(mag)):
            raise ValueError("Invalid location or magnitude")
    except (LookupError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Invalid USGS event record") from exc
    return Mainshock(event_id, when, lat, lon, depth, mag, str(place))


def group_mainshocks(ms: pd.DataFrame, km: float = 300.0, days: float = 730.0) -> np.ndarray:
    """Mainshocks close in space and time share a group, so a split never separates them."""
    n = len(ms)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    lat, lon = ms["latitude"].to_numpy(), ms["longitude"].to_numpy()
    t = pd.to_datetime(ms["time"], utc=True).dt.tz_convert(None).to_numpy()
    for i in range(n):
        d = haversine_km(lat[i], lon[i], lat, lon)
        dt = np.abs((t - t[i]) / np.timedelta64(1, "D"))
        for j in np.where((d <= km) & (dt <= days))[0]:
            parent[find(int(j))] = find(i)
    return np.array([find(i) for i in range(n)])
