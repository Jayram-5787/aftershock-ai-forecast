"""USGS ComCat FDSN event client that pages around the 20,000-event limit.

ComCat refuses (HTTP 400) any query matching more than ``maxAllowed`` events,
so we ask ``/count`` first and bisect the time window until each piece fits.
When caching is enabled, counts and CSV responses are kept for repeat queries.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
import pandas as pd

BASE = "https://earthquake.usgs.gov/fdsnws/event/1"
MAX_ALLOWED = 20_000
# Split below the hard cap: events keep arriving between /count and /query.
SAFE_LIMIT = 19_000
MIN_WINDOW = timedelta(minutes=1)
DEFAULT_CACHE = Path("data/raw/comcat")


def _iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]


def _write_cache(path: Path, text: str) -> None:
    """Publish a complete cache entry even when requests overlap."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as tmp:
        tmp.write(text)
    Path(tmp.name).replace(path)


class ComCat:
    def __init__(
        self,
        cache_dir: Path | None = DEFAULT_CACHE,
        client: httpx.Client | None = None,
        limit: int = SAFE_LIMIT,
    ):
        self.cache_dir = cache_dir
        self.client = client or httpx.Client(timeout=120, follow_redirects=True)
        self.limit = limit

    def _cache_path(self, query: dict, extension: str) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.sha256(json.dumps(query, sort_keys=True).encode()).hexdigest()[:32]
        return self.cache_dir / f"{key}.{extension}"

    def count(self, start: datetime, end: datetime, **params) -> int:
        q = {"starttime": _iso(start), "endtime": _iso(end), "format": "geojson", **params}
        path = self._cache_path(q, "count")
        if path and path.exists():
            return int(path.read_text(encoding="utf-8"))
        r = self.client.get(f"{BASE}/count", params=q)
        r.raise_for_status()
        # Over the cap, /count still answers 200 with {"count", "maxAllowed", "error"}.
        count = int(r.json()["count"])
        if path:
            _write_cache(path, str(count))
        return count

    def windows(
        self, start: datetime, end: datetime, **params
    ) -> Iterator[tuple[datetime, datetime]]:
        """Yield consecutive time windows, in order, that each match <= limit events."""
        stack = [(start, end)]
        while stack:
            a, b = stack.pop()
            if self.count(a, b, **params) <= self.limit:
                yield a, b
                continue
            if b - a <= MIN_WINDOW:
                raise RuntimeError(f"cannot split {a}..{b} below the {self.limit}-event limit")
            mid = a + (b - a) / 2
            stack.append((mid, b))  # pushed first, popped second: windows stay in time order
            stack.append((a, mid))

    def _fetch_csv(self, a: datetime, b: datetime, **params) -> str:
        q = {
            "starttime": _iso(a),
            "endtime": _iso(b),
            "format": "csv",
            "orderby": "time-asc",
            **params,
        }
        path = self._cache_path(q, "csv")
        if path and path.exists():
            return path.read_text(encoding="utf-8")
        r = self.client.get(f"{BASE}/query", params=q)
        r.raise_for_status()
        if r.text.strip():
            columns = r.text.splitlines()[0].split(",")
            if not {"id", "time", "latitude", "longitude", "mag"}.issubset(columns):
                raise ValueError("Missing USGS catalogue columns")
        if path:
            _write_cache(path, r.text)
        return r.text

    def events(self, start: datetime, end: datetime, **params) -> pd.DataFrame:
        """All events in [start, end] matching params, de-duplicated by id, time-sorted."""
        frames = []
        for a, b in self.windows(start, end, **params):
            text = self._fetch_csv(a, b, **params)
            if text.strip():
                frames.append(pd.read_csv(io.StringIO(text)))
        if not frames:
            return pd.DataFrame(columns=["time", "latitude", "longitude", "depth", "mag", "id"])
        df = pd.concat(frames, ignore_index=True)
        # FDSN endtime is inclusive, so an event exactly on a split point can appear twice.
        return df.drop_duplicates("id").sort_values("time", ignore_index=True)
