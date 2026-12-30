# AfterShock AI

**Published by [Jayram Mule](https://github.com/Jayram-5787)** · BMS College of Engineering, Bengaluru · IBM ICE Skill Lab (AI/ML)

AfterShock AI estimates where aftershocks are likely after a large earthquake. It uses events recorded in the first 24 hours and the preceding five years to estimate the probability of at least one M4+ event in each 5 km × 5 km cell over the following 365 days.

The map lets you compare a six-feature logistic regression model (M1) with a distance-only baseline (M0). Click any coloured cell to see both probabilities, the distance to the epicentre and nearby event counts.

> This is a research prototype. It does not predict the next mainshock or issue public warnings.

![The Nepal 2015 forecast showing model probabilities, early events in blue and later observations in green](docs/nepal-demo.png)

*Gorkha, Nepal, 2015. At a 5% threshold, M1 highlights 495 cells. Of the 121 cells that later recorded an M4+ event, 102 fall in the highlighted area. Map tiles © Esri. Earthquake data from USGS ComCat.*

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). The project requests Python 3.12 through `.python-version`. The first installation needs internet access.

If you downloaded the ZIP, extract it and open the folder containing `pyproject.toml`. To clone the GitHub version, use these commands first.

```bash
git clone https://github.com/Jayram-5787/aftershock-ai-forecast.git
cd aftershock-ai-forecast
```

In the project folder, run the following commands.

```bash
uv sync --locked
uv run uvicorn aftershock.api.main:app
```

Open [the map](http://127.0.0.1:8000) or [the interactive API documentation](http://127.0.0.1:8000/docs). Press Ctrl+C to stop the server.

- **Saved examples** include Nepal (2015), Türkiye (2023) and Noto, Japan (2024). All three are excluded from training. After installation, the app can display the forecast grid and observations offline. The Esri background map needs internet access.
- **Live lookup** accepts an eligible USGS event ID such as `us7000pn9s`. The mainshock must be M6+ and at least 24 hours old. Live lookups require internet access. Some historical events may have appeared in training.
- **Configuration** is optional. Copy [.env.example](.env.example) to `.env` and set `AFTERSHOCK_ALLOW_LIVE=0` to disable live queries. Restart the server after editing it. Shell settings take precedence. No API key is required.

## Results

The original evaluation used 163 training earthquakes and three held-out earthquakes. The test set covers 8,484 cells, including 384 that recorded at least one M4+ event.

| Metric | M0 distance baseline | M1 full model |
|---|---:|---:|
| Held-out ROC-AUC | 0.601 | **0.906** |
| Held-out average precision | 0.093 | **0.314** |
| Held-out Brier score (lower is better) | 0.0428 | **0.0357** |
| Five-fold grouped validation ROC-AUC | 0.671 ± 0.029 | **0.836 ± 0.022** |

ROC-AUC measures ranking. A score of 0.906 does not mean 90.6% of predictions were correct. These retrospective results use event times from a catalogue that may have been revised later. A three-earthquake test set gives limited evidence about performance elsewhere.

[Project report (PDF)](docs/PROJECT-REPORT.pdf) · [Report source](docs/PROJECT-REPORT.md) · [Saved results](docs/results.json) · [Methods and references](docs/FACTS.md)

## Test and rebuild

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

The default tests run offline. They regenerate each saved forecast from its catalogue and compare the model scores with the reported results. For all tests, including live USGS checks, use `RUN_NETWORK=1 uv run pytest -q` in Bash. In PowerShell, run the following commands.

```powershell
$env:RUN_NETWORK = "1"
uv run pytest -q
Remove-Item Env:RUN_NETWORK
```

To retrain, run `uv run python scripts/build_demo.py` in a separate copy. It downloads USGS catalogues and replaces the fitted models, saved examples and results. Rerunning it can change scores as catalogues and code change. If you adjust the grid size, radius or label threshold in `.env`, rebuild the model and examples together before using those settings.

## Explore the project

| Component | Files |
|---|---|
| Catalogue download and earthquake grouping | [USGS client](src/aftershock/ingest/comcat.py), [dataset](src/aftershock/dataset.py) |
| Grid, time windows and labels | [Grid](src/aftershock/grid.py), [features](src/aftershock/features.py) |
| Training and evaluation | [Build script](scripts/build_demo.py), [models](src/aftershock/models.py), [fitted coefficients](models/m1.json) |
| Forecasts and interface | [API notes](docs/API-NOTES.md), [FastAPI service](src/aftershock/api/main.py), [map](app/static/index.html) |
| Presentation | [Low-level design slides](pitch/AfterShockAI_LLD.pptx), [speaker script](pitch/LLD_SCRIPT.md) |

## Team and credits

Indurthi Chetan Sai, Ishan Raj (team lead), Ishank A B, Jayram Mule and Jeshub Paul developed AfterShock AI at BMS College of Engineering. Jayram Mule maintains this edition.

[Publisher profile](https://github.com/Jayram-5787) · [Original team repository](https://github.com/IshanRaj-wins/aftershock-ai-forecast) · [Project rights notice](LICENSE) · [Leaflet license](app/static/vendor/leaflet/LICENSE)
