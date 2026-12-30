"""Serve the interactive map, the three saved examples and on-demand forecasts."""

from __future__ import annotations

import json
import re
from datetime import timedelta
from functools import lru_cache

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .. import __publisher__, __version__
from ..config import ROOT, load_settings
from ..dataset import fetch_event, fetch_sequence
from ..forecast import forecast_payload
from ..ingest.comcat import ComCat
from ..models import load_models

EVENT_ID = re.compile(r"[a-z]{2}[a-z0-9]{6,14}")
MIN_LIVE_MAG = 6.0

settings = load_settings()
app = FastAPI(
    title="AfterShock AI",
    version=__version__,
    description=f"Published by {__publisher__}. Research demo for aftershock forecasting.",
    contact={"name": __publisher__, "url": "https://github.com/Jayram-5787"},
)
DATA = settings.static_dir / "data"


@lru_cache(maxsize=1)
def models():
    """Load the two fitted models once per process."""
    return load_models(settings.model_path)


@lru_cache(maxsize=32)
def _cached(event_id: str) -> dict | None:
    path = DATA / f"{event_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def validate_event_id(event_id: str) -> str:
    eid = event_id.strip().lower()
    if not EVENT_ID.fullmatch(eid):
        raise HTTPException(422, "Use a USGS event ID such as us6000jllz.")
    return eid


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": settings.model_path.name,
        "live": settings.allow_live,
        "version": __version__,
        "publisher": __publisher__,
    }


@app.get("/api/events")
def events():
    return json.loads((DATA / "events.json").read_text(encoding="utf-8"))


@app.get("/api/forecast/{event_id}")
def forecast(event_id: str):
    eid = validate_event_id(event_id)
    hit = _cached(eid)
    if hit is not None:
        return hit
    if not settings.allow_live:
        raise HTTPException(404, f"No saved forecast for {eid}. Live forecasts are switched off.")
    return live_forecast(eid)


def live_forecast(eid: str) -> dict:
    """Refresh observations for incomplete windows every time an event is requested."""
    now = pd.Timestamp.now(tz="UTC")
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        try:
            ms = fetch_event(eid, client=client)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        except (httpx.HTTPError, TypeError, ValueError) as exc:
            raise HTTPException(502, "Could not load this event from USGS. Try again.") from exc

        if ms.mag is None or ms.mag < MIN_LIVE_MAG:
            raise HTTPException(422, f"The mainshock must be magnitude {MIN_LIVE_MAG} or larger.")
        cutoff = ms.time + timedelta(hours=settings.t0_hours)
        if now < cutoff:
            raise HTTPException(422, "Forecasts are issued 24 hours after the mainshock.")
        complete = now >= cutoff + timedelta(days=settings.window_days)
        cache = ROOT / "data" / "raw" / "comcat" if complete else None
        cc = ComCat(cache_dir=cache, client=client)
        try:
            ev = fetch_sequence(cc, ms, settings, until=now)
        except (httpx.HTTPError, ValueError, LookupError, RuntimeError, TypeError) as exc:
            raise HTTPException(502, "Could not load the USGS catalogue. Try again.") from exc
    return forecast_payload(ms, ev, models(), settings)


app.mount("/static", StaticFiles(directory=settings.static_dir), name="static")


@app.get("/")
def index():
    return FileResponse(settings.static_dir / "index.html")
