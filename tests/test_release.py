"""Regression tests for the published demo, configuration and external data failures."""

import json
from dataclasses import replace
from datetime import timedelta
from unittest.mock import Mock

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from aftershock.api import main
from aftershock.config import ROOT, Settings, load_settings
from aftershock.dataset import fetch_event
from aftershock.features import Mainshock, build_cells
from aftershock.forecast import forecast_payload
from aftershock.grid import cell_index, make_grid
from aftershock.models import load_models


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "settings", Settings(allow_live=True))
    with TestClient(main.app) as c:
        yield c


def test_dotenv_settings_and_shell_precedence(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        "AFTERSHOCK_ALLOW_LIVE=0  # saved data only\nAFTERSHOCK_CELL_KM=10\n",
        encoding="utf-8",
    )
    for key in ("ALLOW_LIVE", "CELL_KM", "RADIUS_KM", "LABEL_MAG"):
        monkeypatch.delenv(f"AFTERSHOCK_{key}", raising=False)
    settings = load_settings(env)
    assert not settings.allow_live and settings.cell_km == 10
    monkeypatch.setenv("AFTERSHOCK_ALLOW_LIVE", "1")
    assert load_settings(env).allow_live


@pytest.mark.parametrize(
    ("key", "value"), [("ALLOW_LIVE", "maybe"), ("CELL_KM", "0"), ("RADIUS_KM", "nan")]
)
def test_bad_settings_raise_clear_errors(key, value, tmp_path, monkeypatch):
    monkeypatch.setenv(f"AFTERSHOCK_{key}", value)
    with pytest.raises(ValueError, match=key):
        load_settings(tmp_path / ".env")


@pytest.mark.parametrize(("lon0", "lon", "ix"), [(179.9, -179.9, 4), (-179.9, 179.9, -5)])
def test_date_line_cells_and_labels(lon0, lon, ix):
    assert cell_index(0, lon0, 0, lon, 5) == (ix, 0)
    grid = make_grid(0, lon0, 30, 5)
    assert grid.lon.between(-180, 180).all()
    x, y = cell_index(0, lon0, grid.lat, grid.lon, 5)
    np.testing.assert_array_equal((x, y), (grid.ix, grid.iy))
    ms = Mainshock("us00000001", pd.Timestamp("2020-01-01T00:00Z"), 0, lon0, 10, 7.1)
    events = pd.DataFrame(
        [{"time": "2020-01-03", "latitude": 0, "longitude": lon, "mag": 4.0, "id": "after"}]
    )
    cells = build_cells(ms, events, Settings(radius_km=30))
    assert cells.loc[cells.label == 1, "ix"].tolist() == [ix]


@pytest.mark.parametrize("status", [204, 400, 404])
def test_no_event_maps_to_lookup_error(status):
    transport = httpx.MockTransport(lambda _: httpx.Response(status))
    with httpx.Client(transport=transport) as c, pytest.raises(LookupError):
        fetch_event("zz99999999", c)


def test_unreadable_event_has_distinct_error():
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"geometry": None}))
    with httpx.Client(transport=transport) as c, pytest.raises(ValueError):
        fetch_event("zz99999999", c)


def recent_event():
    when = pd.Timestamp.now(tz="UTC") - timedelta(days=3)
    return Mainshock("us0000live", when, 0.0, 179.9, 10.0, 7.1)


@pytest.mark.parametrize("failure", ["fetch_event", "fetch_sequence"])
def test_network_timeout_returns_useful_json(monkeypatch, client, failure):
    monkeypatch.setattr(main, "fetch_event", Mock(return_value=recent_event()))
    monkeypatch.setattr(main, failure, Mock(side_effect=httpx.ReadTimeout("Timeout")))
    response = client.get("/api/forecast/us0000live")
    assert response.status_code == 502
    assert "USGS" in response.json()["detail"]


def test_live_eligibility(monkeypatch, client):
    event = recent_event()
    for ms in (replace(event, mag=5.9), replace(event, time=pd.Timestamp.now(tz="UTC"))):
        monkeypatch.setattr(main, "fetch_event", Mock(return_value=ms))
        assert client.get("/api/forecast/us0000live").status_code == 422


def test_open_window_refreshes_and_can_gain_observations(monkeypatch, client):
    ms = recent_event()
    monkeypatch.setattr(main, "fetch_event", Mock(return_value=ms))
    df = pd.DataFrame(
        [
            {
                "time": ms.time + timedelta(days=2),
                "latitude": 0,
                "longitude": -179.9,
                "mag": 4.1,
                "id": "after",
            }
        ]
    )
    fetch = Mock(side_effect=[df.iloc[0:0], df])
    monkeypatch.setattr(main, "fetch_sequence", fetch)
    first = client.get("/api/forecast/us0000live").json()
    second = client.get("/api/forecast/us0000live").json()
    assert first["metrics"]["positives"] == 0 and second["metrics"]["positives"] == 1
    assert not second["complete_window"]
    assert all(call.args[0].cache_dir is None for call in fetch.call_args_list)


def test_bundled_ui_assets_and_saved_api_work_without_usgs(client, monkeypatch):
    monkeypatch.setattr(main, "settings", Settings(allow_live=False))
    html = client.get("/").text
    for asset in ("leaflet.css", "leaflet.js"):
        path = "/static/vendor/leaflet/" + asset
        assert path in html
        assert client.get(path).status_code == 200
    assert "Jayram Mule" in html
    assert client.get("/api/health").json()["live"] is False
    events = client.get("/api/events").json()
    assert [e["id"] for e in events] == list(Settings().heldout_ids)
    for event in events:
        result = client.get("/api/forecast/" + event["id"].upper()).json()
        assert result["event"]["id"] == event["id"]
        assert len(result["cells"]) == event["cells"]


def test_saved_model_reproduces_all_three_forecasts_and_pooled_metrics():
    """Verify the actual model, not just the previously exported API responses."""
    results = json.loads((ROOT / "docs/results.json").read_text(encoding="utf-8"))
    models = load_models(Settings().model_path)
    frames = []
    for eid in Settings().heldout_ids:
        saved = json.loads((main.DATA / f"{eid}.json").read_text(encoding="utf-8"))
        settings = Settings(**saved["settings"])
        event = saved["event"].copy()
        event["time"] = pd.Timestamp(event["time"])
        ms = Mainshock(**event)
        catalogue = pd.read_csv(main.DATA / f"{eid}_catalog.csv")
        rebuilt = forecast_payload(ms, catalogue, models, settings)
        np.testing.assert_allclose(rebuilt["cells"], saved["cells"], atol=1e-7)
        assert rebuilt["metrics"] == pytest.approx(saved["metrics"])
        frames.append(build_cells(ms, catalogue, settings))
    test = pd.concat(frames, ignore_index=True)
    assert len(test) == results["test_cells"]
    for name, model in models.items():
        p = model.predict_proba(test)
        assert results["test"][name] == {
            "roc_auc": round(float(roc_auc_score(test.label, p)), 3),
            "pr_auc": round(float(average_precision_score(test.label, p)), 3),
            "brier": round(float(brier_score_loss(test.label, p)), 4),
        }
