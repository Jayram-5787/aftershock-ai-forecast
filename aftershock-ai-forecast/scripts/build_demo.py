"""One command: fetch catalogues, build the cell table, train M0/M1, evaluate, export the demo.

uv run python scripts/build_demo.py            # uses the on-disk ComCat cache when present
uv run python scripts/build_demo.py --max 60   # fewer mainshocks for a quick run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from aftershock.config import ROOT, load_settings
from aftershock.dataset import fetch_mainshocks, fetch_sequence, group_mainshocks, to_mainshock
from aftershock.features import FEATURES, build_cells
from aftershock.forecast import forecast_payload
from aftershock.ingest.comcat import ComCat
from aftershock.models import new_m0, new_m1, save_models


def metrics(y, p) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 3),
        "pr_auc": round(float(average_precision_score(y, p)), 3),
        "brier": round(float(brier_score_loss(y, p)), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=0, help="cap on training mainshocks (0 = all)")
    args = ap.parse_args()
    s = load_settings()
    cc = ComCat(cache_dir=ROOT / "data" / "raw" / "comcat")
    t_start = time.time()

    ms_df = fetch_mainshocks(cc, s)
    ms_df["group"] = group_mainshocks(ms_df)
    held_groups = set(ms_df.loc[ms_df["id"].isin(s.heldout_ids), "group"])
    ms_df["split"] = np.where(ms_df["group"].isin(held_groups), "test", "train")
    # Only the named held-out quakes are test events; others in their groups are dropped
    # (not trained on) so no sequence leaks across the split.
    ms_df = ms_df[(ms_df["split"] == "train") | ms_df["id"].isin(s.heldout_ids)]
    train_ids = ms_df.loc[ms_df["split"] == "train", "id"].tolist()
    if args.max:
        rng = np.random.default_rng(s.seed)
        train_ids = sorted(rng.choice(train_ids, size=min(args.max, len(train_ids)), replace=False))
    ms_df = ms_df[ms_df["id"].isin(train_ids) | ms_df["id"].isin(s.heldout_ids)]
    print(f"mainshocks: {len(train_ids)} train, {ms_df['split'].eq('test').sum()} test")

    tables, seqs = [], {}
    for i, row in enumerate(ms_df.itertuples(index=False), 1):
        ms = to_mainshock(row._asdict())
        ev = fetch_sequence(cc, ms, s)
        seqs[ms.id] = (ms, ev)
        cells = build_cells(ms, ev, s)
        cells["split"], cells["group"] = row.split, row.group
        tables.append(cells)
        if i % 20 == 0:
            print(f"  built {i}/{len(ms_df)} sequences")
    df = pd.concat(tables, ignore_index=True)
    s.data_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(s.data_dir / "cells.csv.gz", index=False)
    ms_df.to_csv(s.data_dir / "mainshocks.csv", index=False)

    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    assert set(tr["event_id"]).isdisjoint(te["event_id"]), "leak: event in train and test"

    # Grouped 5-fold CV on the training events (model selection would happen here, never on test).
    cv = {"M0": [], "M1": []}
    for a, b in GroupKFold(n_splits=5).split(tr, tr["label"], tr["group"]):
        for name, mk in (("M0", new_m0), ("M1", new_m1)):
            m = mk().fit(tr.iloc[a], tr["label"].iloc[a], seed=s.seed)
            cv[name].append(roc_auc_score(tr["label"].iloc[b], m.predict_proba(tr.iloc[b])))

    m0 = new_m0().fit(tr, tr["label"], seed=s.seed)
    m1 = new_m1().fit(tr, tr["label"], seed=s.seed)
    models = {"M0": m0, "M1": m1}
    res = {
        "built_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M"),
        "train_events": int(tr["event_id"].nunique()),
        "train_cells": len(tr),
        "train_positive_rate": round(float(tr["label"].mean()), 4),
        "test_events": sorted(te["event_id"].unique().tolist()),
        "test_cells": len(te),
        "test_positive_rate": round(float(te["label"].mean()), 4),
        "cv_auc": {
            k: [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)] for k, v in cv.items()
        },
        "test": {k: metrics(te["label"], m.predict_proba(te)) for k, m in models.items()},
        "coef": dict(zip(FEATURES, np.round(m1.coef, 3).tolist(), strict=True)),
    }
    save_models(s.model_path, models, {"features": FEATURES, "results": res})

    out = s.static_dir / "data"
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for eid in s.heldout_ids:
        if eid not in seqs:
            continue
        ms, ev = seqs[eid]
        payload = forecast_payload(ms, ev, models, s)
        (out / f"{eid}.json").write_text(json.dumps(payload), encoding="utf-8")
        ev.to_csv(out / f"{eid}_catalog.csv", index=False)  # sample data, shipped in the repo
        index.append({**payload["event"], **payload["metrics"]})
    (out / "events.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    res["per_event"] = index
    (ROOT / "docs" / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("train_events", "cv_auc", "test")}, indent=1))
    print(f"done in {time.time() - t_start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
