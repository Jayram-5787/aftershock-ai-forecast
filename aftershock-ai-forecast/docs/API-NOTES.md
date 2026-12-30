# AfterShock AI API

Published by Jayram Mule

Start the app with `uv run uvicorn aftershock.api.main:app` from the repository root after installing dependencies. The local [API explorer](http://127.0.0.1:8000/docs) lists request parameters and responses.

## Routes

| Method and path | Behaviour |
|---|---|
| `GET /` | Opens the Leaflet interface. |
| `GET /api/health` | Reports service status, model filename, live mode, version and publisher. |
| `GET /api/events` | Lists the three saved examples and their metrics. |
| `GET /api/forecast/{event_id}` | Returns a saved example or requests a live USGS forecast. |

A request to [the Nepal endpoint](http://127.0.0.1:8000/api/forecast/us20002926) returns the event, settings, cell data, observation points, window status and metrics. Read each row of `cells` in the order specified by `cell_columns`. The shipped version uses the following fields.

| Field | Meaning |
|---|---|
| `lat`, `lon` | Centre of the grid cell in degrees |
| `p_m1`, `p_m0` | Full model and baseline probabilities, rounded to four decimal places for display |
| `label` | Whether an observed M4+ event fell in the cell during the window so far |
| `dist_km` | Distance to the epicentre in kilometres |
| `early_n`, `bg_n` | Counts within 10 km during the first day and the five preceding years |

When `complete_window` is false, labels reflect observations to date. A zero can still become a one. The interface withholds final scores while the observation window is open. Only the three saved events were held out for evaluation.

## Live queries

An ID contains two letters followed by 6 to 14 letters or digits. For example, `us7000pn9s` identifies the March 2025 Myanmar earthquake. The server checks the mainshock magnitude and whether 24 hours have elapsed.

| HTTP status | Meaning |
|---|---|
| 404 | The event was not found, or live mode is off and the event has no saved forecast. |
| 422 | The ID is invalid, the magnitude is below 6.0 or the event is too recent. |
| 502 | USGS could not supply a usable event record or catalogue. Retry or choose a saved example. |

## Catalogue handling

The [USGS ComCat client](../src/aftershock/ingest/comcat.py) queries the [FDSN event service](https://earthquake.usgs.gov/fdsnws/event/1/). It splits time ranges above 19,000 matches, leaving room under the 20,000-event query limit. Inclusive time boundaries can produce duplicates, so the client removes duplicate event IDs.

The server reads bundled examples locally. It fetches the event record for each live request and refreshes observations for incomplete windows. It can reuse catalogue counts and CSVs under `data/raw/comcat/` for completed windows. The training script uses the same cache. A new query or an incomplete cache needs network access.

The [finite-fault parser](../src/aftershock/ingest/finite_fault.py) reads USGS `complete_inversion.fsp` files. These data support further research. They are outside the six inputs of the current forecast model.
