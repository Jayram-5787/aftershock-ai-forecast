"""Turn a mainshock + catalogue into the JSON the map shows."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from .config import Settings
from .features import Mainshock, build_cells, prep_events
from .models import LogitModel


def auc(y, p) -> float | None:
    """ROC-AUC, or None when only one class is present."""
    y = np.asarray(y)
    if len(y) == 0 or y.min() == y.max():
        return None
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p))


def forecast_payload(
    ms: Mainshock, events: pd.DataFrame, models: dict[str, LogitModel], s: Settings
) -> dict:
    cells = build_cells(ms, events, s)
    p1 = models["M1"].predict_proba(cells)
    p0 = models["M0"].predict_proba(cells)
    ev = prep_events(events)
    t0 = ms.time + timedelta(hours=s.t0_hours)
    early = ev[(ev["time"] > ms.time) & (ev["time"] <= t0) & (ev["id"] != ms.id)]
    end = t0 + timedelta(days=s.window_days)
    later = ev[
        (ev["time"] > t0) & (ev["time"] <= end) & (ev["mag"] >= s.label_mag) & (ev["id"] != ms.id)
    ]
    has_truth = pd.Timestamp.now(tz="UTC") >= end

    def pts(df):
        cols = ["latitude", "longitude", "mag"]
        return df[cols].round(3).to_numpy().tolist()

    rows = np.column_stack(
        [
            cells["lat"].round(4),
            cells["lon"].round(4),
            np.round(p1, 4),
            np.round(p0, 4),
            cells["label"],
            np.round(10 ** cells["log_dist_epi"] - 1, 1),
            np.round(10 ** cells["log_early_count"] - 1),
            np.round(10 ** cells["log_bg_count"] - 1),
        ]
    ).tolist()
    return {
        "event": {
            "id": ms.id,
            "place": ms.place,
            "time": ms.time.isoformat(),
            "lat": ms.lat,
            "lon": ms.lon,
            "depth": ms.depth,
            "mag": ms.mag,
        },
        "settings": {
            "cell_km": s.cell_km,
            "radius_km": s.radius_km,
            "t0_hours": s.t0_hours,
            "window_days": s.window_days,
            "label_mag": s.label_mag,
        },
        "cell_columns": ["lat", "lon", "p_m1", "p_m0", "label", "dist_km", "early_n", "bg_n"],
        "cells": rows,
        "early_aftershocks": pts(early),
        "later_aftershocks": pts(later),
        "complete_window": bool(has_truth),
        "metrics": {
            "auc_m1": auc(cells["label"], p1),
            "auc_m0": auc(cells["label"], p0),
            "positives": int(cells["label"].sum()),
            "cells": len(cells),
        },
    }
