"""Offline unit tests for grid, features, labels, models and the API (IDs match the LLD deck)."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from aftershock.config import Settings
from aftershock.features import FEATURES, Mainshock, build_cells
from aftershock.grid import haversine_km, make_grid
from aftershock.models import LogitModel, new_m0, new_m1

S = Settings(radius_km=30.0, cell_km=5.0)
MS = Mainshock("us0000test", pd.Timestamp("2020-01-01T00:00Z"), 28.0, 85.0, 10.0, 7.5, "Test")


def _events(rows):
    return pd.DataFrame(rows, columns=["time", "latitude", "longitude", "depth", "mag", "id"])


def _seq():
    return _events(
        [
            ("2017-06-01T00:00Z", 28.01, 85.01, 10, 4.2, "bg1"),  # background
            ("2020-01-01T05:00Z", 28.02, 85.00, 10, 4.5, "early1"),  # first 24 h
            ("2020-03-01T00:00Z", 28.00, 85.00, 10, 5.0, "late1"),  # label window
            ("2020-03-02T00:00Z", 28.20, 85.20, 10, 3.0, "small"),  # below label magnitude
        ]
    )


def test_ut01_haversine_known_distance():
    # One degree of latitude is about 111.2 km on a 6371 km sphere.
    assert haversine_km(0.0, 0.0, 1.0, 0.0) == pytest.approx(111.19, abs=0.05)


def test_ut02_grid_size_and_spacing():
    g = make_grid(28.0, 85.0, 30.0, 5.0)
    assert len(g) > 0 and (np.hypot(g.x_km, g.y_km) <= 30.0).all()
    assert sorted(set(np.diff(np.sort(g.x_km.unique())))) == [5.0]


def test_ut03_grid_rejects_bad_settings():
    with pytest.raises(ValueError):
        make_grid(0, 0, -1, 5)


def test_ut04_labels_are_binary_and_use_window_only():
    cells = build_cells(MS, _seq(), S)
    assert set(cells["label"].unique()) <= {0, 1}
    assert cells["label"].sum() == 1  # only late1; the M3.0 event is below label_mag


def test_ut05_features_ignore_events_after_t0():
    """Leakage check: adding future events must not change any feature."""
    base = build_cells(MS, _seq(), S)
    extra = _events([("2020-06-01T00:00Z", 28.0, 85.0, 10, 6.0, "future")])
    more = build_cells(MS, pd.concat([_seq(), extra]), S)
    pd.testing.assert_frame_equal(base[FEATURES], more[FEATURES])


def test_ut06_early_aftershock_counted():
    cells = build_cells(MS, _seq(), S)
    assert cells["log_early_count"].max() > 0
    assert cells["log_bg_count"].max() > 0


def test_ut07_model_outputs_probabilities():
    cells = build_cells(MS, _seq(), S)
    y = (cells["log_dist_epi"] < cells["log_dist_epi"].median()).astype(int)
    for m in (new_m0(), new_m1()):
        p = m.fit(cells, y).predict_proba(cells)
        assert ((p >= 0) & (p <= 1)).all() and len(p) == len(cells)


def test_ut08_empty_input_returns_empty():
    cells = build_cells(MS, _seq(), S)
    y = (cells["log_dist_epi"] < cells["log_dist_epi"].median()).astype(int)
    m = new_m1().fit(cells, y)
    assert m.predict_proba(cells.iloc[0:0]).size == 0


def test_ut09_model_json_round_trip():
    cells = build_cells(MS, _seq(), S)
    y = (cells["log_dist_epi"] < cells["log_dist_epi"].median()).astype(int)
    m = new_m1().fit(cells, y)
    m2 = LogitModel.from_dict(m.to_dict())
    np.testing.assert_allclose(m.predict_proba(cells), m2.predict_proba(cells))


@pytest.fixture
def api(monkeypatch):
    import aftershock.api.main as main

    monkeypatch.setattr(main, "settings", Settings(allow_live=False))
    with TestClient(main.app) as client:
        yield client


def test_ut10_api_rejects_malformed_id(api):
    assert api.get("/api/forecast/DROP TABLE").status_code == 422


def test_ut11_api_unknown_id_is_404_when_live_off(api):
    assert api.get("/api/forecast/zz99999999").status_code == 404


def test_ut12_api_health(api):
    assert api.get("/api/health").json()["status"] == "ok"
