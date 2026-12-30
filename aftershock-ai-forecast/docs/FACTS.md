# Evidence behind the demo

Published by Jayram Mule for the AfterShock AI team at BMS College of Engineering.

The figures below describe the saved evaluation from 28 November 2026. The [project report](PROJECT-REPORT.md) explains the method and its limitations. The [19-slide presentation](../pitch/AfterShockAI_LLD.pptx) covers the system design and demonstration.

## Forecast definition

| Quantity | Value | Where to check |
|---|---|---|
| Training selection | M7+ mainshocks at depths of up to 70 km, 2010–2024 | [Selection and grouping](../src/aftershock/dataset.py) |
| Mainshock grouping | Linked events within 300 km and 730 days | [Grouping code](../src/aftershock/dataset.py) |
| Grid | 5 km squares with centres within 150 km of the epicentre | [Grid calculation](../src/aftershock/grid.py) |
| Forecast time | 24 hours after the mainshock | [Default settings](../src/aftershock/config.py) |
| Features | Distance, first-day counts and nearest event, background counts, mainshock magnitude and depth | [Feature engineering](../src/aftershock/features.py) |
| Positive cell | At least one M4+ event after the cutoff and up to 365 days later | [Label calculation](../src/aftershock/features.py) |
| Models | M0 uses distance alone. M1 uses all six features. Both use logistic regression. | [Model code](../src/aftershock/models.py) |
| Live lookup | M6+ and at least 24 hours old | [API](../src/aftershock/api/main.py) |

The event-time cutoff excludes later events from the model inputs. The historical catalogue can contain revisions made after the forecast time. The evaluation therefore describes a retrospective experiment.

## Reported scores

[Saved results](results.json) contain the original train and test counts, cross-validation scores, pooled metrics and per-event results. The [trained models](../models/m1.json) include fitted parameters and an evaluation summary.

| Earthquake | USGS event ID | Cells with an M4+ event | M0 ROC-AUC | M1 ROC-AUC |
|---|---|---:|---:|---:|
| Gorkha, Nepal, 2015 | [us20002926](../app/static/data/us20002926.json) | 121 | 0.50 | 0.92 |
| Kahramanmaraş, Türkiye, 2023 | [us6000jllz](../app/static/data/us6000jllz.json) | 196 | 0.57 | 0.86 |
| Noto Peninsula, Japan, 2024 | [us6000m0xl](../app/static/data/us6000m0xl.json) | 67 | 0.86 | 0.92 |

Each earthquake contributes 2,828 cells. The 8,484 test cells include 384 positives. The pooled ROC-AUC is 0.906 for M1 and 0.601 for M0. This comparison pools cell scores across earthquakes. Averaging the three displayed scores gives a different quantity.

The [release tests](../tests/test_release.py) recompute the three predictions and their pooled metrics from the included CSV catalogues. Reproducing the five-fold training scores requires the full training run. The saved model predates the correction to longitude wrapping at the International Date Line.

## Sources

- [USGS ANSS Comprehensive Earthquake Catalog](https://earthquake.usgs.gov/fdsnws/event/1/) supplies event times, locations, depths and magnitudes.
- [DeVries et al. (2018)](https://doi.org/10.1038/s41586-018-0438-y) studied aftershock locations using deep learning.
- [Mignan and Broccardo (2019)](https://doi.org/10.1038/s41586-019-1582-8) compared simpler and more complex models for aftershock prediction.
- The app bundles [Leaflet](../app/static/vendor/leaflet/LICENSE) for rendering. It loads Esri World Dark Gray Base and Reference tiles when available.
