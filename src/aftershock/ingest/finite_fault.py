"""Download and parse USGS finite-fault slip models (SRCMOD FSP format)."""

from __future__ import annotations

import re
from pathlib import Path

import httpx
import pandas as pd

EVENT_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
DEFAULT_CACHE = Path("data/raw/finite_fault")
COLUMNS = ["segment", "lat", "lon", "depth", "strike", "dip", "rake", "slip", "length", "width"]

_NUM = r"(-?[\d.]+(?:[eE][-+]?\d+)?)"


def download_fsp(
    event_id: str, cache_dir: Path = DEFAULT_CACHE, client: httpx.Client | None = None
) -> Path:
    """Fetch the preferred finite-fault product's complete_inversion.fsp for a ComCat event."""
    path = cache_dir / f"{event_id}.fsp"
    if path.exists():
        return path
    client = client or httpx.Client(timeout=120, follow_redirects=True)
    r = client.get(EVENT_URL, params={"eventid": event_id, "format": "geojson"})
    r.raise_for_status()
    products = r.json()["properties"]["products"].get("finite-fault", [])
    if not products:
        raise LookupError(f"{event_id} has no finite-fault product")
    best = max(products, key=lambda p: (p.get("preferredWeight", 0), p["updateTime"]))
    url = best["contents"]["complete_inversion.fsp"]["url"]
    r = client.get(url)
    r.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(r.text, encoding="utf-8")
    return path


def _grab(name: str, line: str) -> float | None:
    m = re.search(name + r"\s*=\s*" + _NUM, line)
    return float(m.group(1)) if m else None


def parse_fsp(text: str) -> pd.DataFrame:
    """Parse an FSP file into one row per subfault patch.

    ``depth`` is the patch-centre depth (km), ``slip`` in metres, ``length`` and
    ``width`` the patch size along strike and down dip (km, from ``Dx``/``Dz``).
    Strike and dip come from each ``SEGMENT`` header in multi-segment files,
    otherwise from the global ``Mech`` line.
    """
    strike = dip = dx = dz = None
    seg = 1
    cols: list[str] | None = None
    rows = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("%"):
            if m := re.match(r"%\s*SEGMENT\s*#\s*(\d+)", line):
                seg = int(m.group(1))
                strike, dip = _grab("STRIKE", line), _grab("DIP", line)
            elif re.match(r"%\s*Mech\s*:", line):
                strike, dip = _grab("STRK", line), _grab("DIP", line)
            elif re.match(r"%\s*Invs\s*:", line) and "Dx" in line:
                dx, dz = _grab("Dx", line), _grab("Dz", line)
            elif re.match(r"%\s*LAT\s+LON", line):
                cols = line.lstrip("%").split()
            continue
        if cols is None:
            raise ValueError("data row before the LAT LON column header")
        vals = dict(zip(cols, map(float, line.split()), strict=False))
        rows.append(
            {
                "segment": seg,
                "lat": vals["LAT"],
                "lon": vals["LON"],
                "depth": vals["Z"],
                "strike": strike,
                "dip": dip,
                "rake": vals["RAKE"],
                "slip": vals["SLIP"],
                "length": dx,
                "width": dz,
            }
        )
    df = pd.DataFrame(rows, columns=COLUMNS)
    if df.empty or df[["strike", "dip", "length", "width"]].isna().any().any():
        raise ValueError("FSP has no patches or is missing strike/dip or Dx/Dz")
    return df
