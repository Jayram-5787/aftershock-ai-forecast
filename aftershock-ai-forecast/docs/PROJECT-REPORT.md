# AfterShock AI

**Forecasting aftershock locations with machine learning**

Published by Jayram Mule

| Project details | IBM ICE Skill Lab (AI/ML), 2026 |
|---|---|
| Institution | BMS College of Engineering, Bengaluru |
| Team | Indurthi Chetan Sai, Ishan Raj (team lead), Ishank A B, Jayram Mule and Jeshub Paul |
| Publisher repository | https://github.com/Jayram-5787/aftershock-ai-forecast |
| Original team source | https://github.com/IshanRaj-wins/aftershock-ai-forecast |
| Model evaluation | 28 November 2026 |

## What does the map show?

A day after a major earthquake, which nearby areas are most likely to experience an aftershock? AfterShock AI divides the area into 5 km × 5 km cells. For each cell, it estimates the chance of at least one event of magnitude 4.0 or greater (M4+) over the next 365 days.

The team tested two models on three earthquakes excluded from training. Across 8,484 test cells, the six-feature model (M1) achieved a **ROC-AUC of 0.906**. The distance-only baseline (M0) scored **0.601**.

## Nepal, 2015

The distance model assigns similar probabilities to cells equally far from the epicentre. M1 also uses the pattern of first-day aftershocks and past earthquakes in the area.

At a 5% threshold, M0 selected 1,112 cells, including 48 of the 121 cells that later recorded an M4+ event. M1 selected 495 cells, including 102 of those 121. These counts use the rounded probabilities in `app/static/data/us20002926.json`.

> This research prototype estimates where aftershocks may occur after a known earthquake. It does not predict the next mainshock or issue public warnings.

---

## Data and methods

### Earthquake catalogue

The training pipeline queries the USGS ANSS Comprehensive Earthquake Catalog (ComCat) for earthquakes of magnitude 7.0 or greater at depths of 70 km or less from 2010 through 2024. It splits large requests into time intervals and caches the downloaded catalogue files on disk.

For each mainshock, the pipeline collects M4+ events within 170 km, starting five years before the mainshock and ending 365 days after the forecast time. The forecast grid contains 2,828 cells with centres within 150 km of the epicentre.

### How a cell becomes a training example

The forecast time is 24 hours after the mainshock. The model uses the following six inputs. For the first four, the pipeline adds one to the measurement and takes its base-10 logarithm.

| Feature | Measurement |
|---|---|
| `log_dist_epi` | Distance from the cell centre to the epicentre in kilometres |
| `log_early_count` | First-day event count within 10 km of the cell centre |
| `log_early_nearest` | Distance to the nearest first-day event, capped at 300 km |
| `log_bg_count` | Events within 10 km over the five years before the mainshock |
| `mainshock_mag` | Mainshock magnitude |
| `mainshock_depth` | Mainshock depth in kilometres |

The label is 1 if the cell records an M4+ event after the forecast time and within the next 365 days. Otherwise it is 0. The function `build_cells` separates inputs from labels by event time. A unit test checks that adding a later event leaves the six inputs unchanged.

### Training and validation

Mainshocks within 300 km and 730 days of each other belong to the same group. The pipeline reserves the Nepal, Türkiye and Noto events for testing and excludes other mainshocks in their groups. The final dataset contains 166 earthquakes and 469,448 cells.

| Split | Earthquakes | Cells | Positive cells |
|---|---:|---:|---:|
| Training | 163 | 460,964 | 5.76% |
| Held-out test | 3 | 8,484 | 4.53% |

Both models use logistic regression with standardised inputs, C = 1.0 and seed 42. M0 uses only distance to the epicentre. M1 uses all six inputs. Five-fold cross-validation keeps each earthquake group in a single fold and fits the scaling parameters on that fold's training data.

---

## Results and interpretation

The results below come from `docs/results.json` and the saved model in `models/m1.json`. The 28 November 2026 evaluation pooled all 8,484 test cells. Of these, 384 recorded at least one M4+ event during the forecast window.

### Model comparison

| Metric | M0 baseline | M1 full model |
|---|---:|---:|
| Test ROC-AUC | 0.601 | **0.906** |
| Test average precision | 0.093 | **0.314** |
| Test Brier score | 0.0428 | **0.0357** |
| Grouped validation ROC-AUC | 0.671 ± 0.029 | **0.836 ± 0.022** |

ROC-AUC measures how well a model ranks cells. For a random pair of cells, one with an event and one without, M1 ranked the cell with an event higher 90.6% of the time, counting ties as half. This ranking score does not measure classification accuracy.

Average precision summarises the trade-off between precision and recall. The results file stores it under `pr_auc`. A lower Brier score means a smaller average squared error in the predicted probabilities. Validation scores show the mean and standard deviation across five folds.

### Performance by earthquake

| Earthquake | M0 ROC-AUC | M1 ROC-AUC | Cells hit / total |
|---|---:|---:|---:|
| Nepal 2015, M7.8 | 0.50 | **0.92** | 121 / 2,828 |
| Türkiye 2023, M7.8 | 0.57 | **0.86** | 196 / 2,828 |
| Noto, Japan 2024, M7.5 | 0.86 | **0.92** | 67 / 2,828 |

M1 ranked cells better than M0 in each case. The largest improvement occurred in Nepal. The two largest standardised M1 coefficients in absolute value were distance to the nearest first-day event (−0.694) and background event count (+0.436).

### Limits of the evidence

**Retrospective data.** The cutoff uses the time each earthquake occurred. USGS may revise records later, so these results cannot establish what a live system would have known after exactly 24 hours.

**Generalisability.** The test set covers three earthquakes. Nearby cells share information, and catalogue completeness varies by region. The team did not separately calibrate the probabilities. Estimates for smaller or deeper mainshocks extend beyond the training criteria.

**Geography.** The model represents the mainshock as a point, which can miss the shape of long ruptures. This release corrects longitude wrapping at the International Date Line. The scores above describe the saved evaluation before that change.

---

## Running the prototype

### Local setup

With Python 3.12 and uv, run these commands from the repository root to start FastAPI.

```bash
uv sync --locked
uv run uvicorn aftershock.api.main:app
```

Open http://127.0.0.1:8000 in a browser. Select a saved earthquake, switch between M0 and M1 and move the probability threshold. Click a cell to inspect its inputs. Toggle the overlays to compare the first-day events with those observed later.

After installation, the bundled Leaflet controls and three saved examples work offline. The Esri background map and live USGS requests require internet access. Live requests require an eligible M6+ event at least 24 hours old. A historical event requested live may have been part of the training data.

### Service and tests

| FastAPI endpoint | Response |
|---|---|
| `GET /api/health` | Service status and live forecast availability |
| `GET /api/events` | List of saved earthquakes and metrics |
| `GET /api/forecast/{event_id}` | Saved forecast or a live forecast when enabled |

Run `uv run pytest -q` for the offline tests. Set the environment variable `RUN_NETWORK=1` to include network tests. To rebuild the dataset and models, run `uv run python scripts/build_demo.py` in a separate copy. This requires internet access and overwrites saved outputs. Catalogue revisions and code changes may alter the results.

### Future work

Test whether rupture geometry, mapped faults and Coulomb stress changes improve forecasts. The project includes a finite-fault parser, but the model does not yet compute stress changes. Further experiments could compare calibrated models against M0 and evaluate daily, weekly and monthly forecasts before public deployment.

### References

1. USGS. ANSS Comprehensive Earthquake Catalog. https://earthquake.usgs.gov/fdsnws/event/1/
2. DeVries, P. M. R. et al. (2018). Deep learning of aftershock patterns following large earthquakes. Nature 560, 632-634.
3. Mignan, A. and Broccardo, M. (2019). One neuron versus deep learning in aftershock prediction. Nature 574, E1-E3.
4. Okada, Y. (1992). Internal deformation due to shear and tensile faults in a half-space. Bulletin of the Seismological Society of America 82(2), 1018-1040.
