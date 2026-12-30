# AfterShock AI presentation script

**Published by Jayram Mule** on [GitHub](https://github.com/Jayram-5787/aftershock-ai-forecast)

[Original team repository](https://github.com/IshanRaj-wins/aftershock-ai-forecast) and [19-slide presentation](AfterShockAI_LLD.pptx)

Allow about 10 minutes for the five speakers and another two minutes for the demonstration. Use the figures from the [saved evaluation](../docs/results.json) dated 28 November 2026.

| Speaker | Slides | Topic | Time |
|---|---|---|---|
| Ishan Raj, team leader | 1–3 and 19 | Introduction and demonstration | 2 min + 2 min demo |
| Indurthi Chetan Sai | 4–8 | Training, the map and validation | 2 min |
| Ishank A B | 9–11 | Components, settings and API | 2 min |
| Jayram Mule | 12–14 | Data design, access and caching | 2 min |
| Jeshub Paul | 15–18 | Tests, results and limitations | 2 min |

## Ishan Raj, slides 1–3

**Slide 1. AfterShock AI**

Good afternoon. I’m Ishan Raj, the team leader. Five of us at BMS College of Engineering built AfterShock AI. Imagine that a major earthquake struck yesterday. With the information we have after 24 hours, where might we see more aftershocks over the next year?

**Slide 2. Contents**

We’ll show how we turn catalogue records into a probability map, then explain how we tested it. We’ll close with a demonstration using the 2015 Nepal earthquake.

**Slide 3. Introduction**

We draw a grid around the epicentre. For each 5 km square, we ask whether at least one earthquake of magnitude 4 or higher occurs in the 365 days after that first day. The output is a probability for each square.

Our inputs include five years of earthquake history, the mainshock itself and the first day of aftershocks. We use the later events to check how well the model did. We compare it with a simpler model that uses only distance from the epicentre.

Chetan will walk us through the training and the map.

## Indurthi Chetan Sai, slides 4–8

**Slide 4. Training sequence**

We start with USGS catalogue records for magnitude 7 or larger earthquakes from 2010 through 2024, at depths of up to 70 km. We group earthquakes within 300 km and 730 days of each other. If a group contains a test earthquake, we leave the whole group out of training.

The build script makes a table of grid cells, runs five-fold cross-validation on the training groups and fits both models. Then it evaluates them on three separate test earthquakes. New or uncached catalogue requests need an internet connection.

**Slide 5. Forecast request sequence**

The three examples come with the project. For a live request, the server looks up the event and its nearby catalogue records. The network response time can vary. For a recent earthquake, only part of the 365-day observation period may have passed.

**Slide 6. Using the map**

The colours show estimated probabilities. The threshold controls which cells appear. Click a coloured cell to compare the two scores and inspect local earthquake counts.

**Slide 7. Inputs and defaults**

The default threshold is 0.05, or 5%. Blue dots show early events. We start with later observations hidden so you can inspect the forecast before comparing it with the outcome.

**Slide 8. Validation**

The browser checks the ID format. The API checks it again and verifies the event. An unknown event returns 404. A malformed ID, an earthquake below magnitude 6 or an event less than 24 hours old returns 422. A failed USGS request can return 502.

Ishank will explain the code behind these steps.

## Ishank A B, slides 9–11

**Slide 9. Python components**

The ComCat client splits large catalogue queries into smaller time intervals. The grid code places each event in a cell, including when the area crosses the international date line. For example, 179.9 degrees east and 179.9 degrees west are only 0.2 degrees apart in longitude.

The feature builder measures distance from the epicentre, nearby early events, distance to the nearest early event and background activity. Mainshock magnitude and depth complete the six inputs. We use scikit-learn to fit both models and NumPy to score cells from the saved parameters.

**Slide 10. Settings**

Our default grid uses 5 km cells whose centres lie within 150 km of the epicentre. We issue the forecast at hour 24. We count qualifying events strictly after that cutoff through the next 365 days.

The application reads optional settings from a local `.env` file. Shell variables take priority. We keep the original settings for the saved examples. A different grid or magnitude threshold calls for rebuilding the model and sample forecasts together.

**Slide 11. Interfaces**

The health endpoint reports the version and whether live requests are enabled. The events endpoint lists the examples. The forecast endpoint returns both models’ probabilities, observed events and a flag showing whether the observation window is complete.

Jayram will explain how the files and caches work.

## Jayram Mule, slides 12–14

**Slide 12. Dataset files**

I’m Jayram Mule. Let’s look at one row of the dataset. It describes one square on the map for one earthquake. Since different maps can have the same grid coordinates, we identify each row using the earthquake ID and the two cell indices.

The saved evaluation contains 469,448 rows from 166 earthquakes. Each row has six inputs and a label. A label of one means at least one M4+ event occurred inside that square during the forecast window. Only 4.5% of the test cells have a positive label. That’s why plain accuracy can be misleading.

**Slide 13. Access and design choices**

The build script writes the training tables, the model and the sample forecasts. The web interface reads forecast data through the API.

A key design choice is the cutoff. An aftershock at exactly hour 24 can affect the inputs. One that happens an hour later can affect the label. We test this by adding a later event and checking that the six inputs remain unchanged.

**Slide 14. Sessions and caching**

Each forecast request includes the event ID, so the server doesn’t need a user login or session. It keeps the model and loaded examples in memory.

For a live request, it computes the forecast again. If the full year has elapsed, it can reuse catalogue counts and downloaded records from disk. If observations are still arriving, it requests fresh data. Restarting the server clears the memory cache. The saved files remain on disk.

Jeshub will show how we tested the model and what the scores mean.

## Jeshub Paul, slides 15–18

**Slide 15. Tests**

The table shows selected offline tests. UT-05 checks that adding a later event leaves the features unchanged. UT-10 checks an invalid event ID. UT-11 checks an unknown ID when live mode is off. UT-12 checks the health endpoint. GitHub Actions runs the offline suite on pushes and pull requests. The optional network tests contact USGS.

**Slide 16. Results**

In the saved evaluation, M1 scored 0.906 on ROC-AUC across 8,484 test cells, compared with 0.601 for the distance baseline. This measures how well each model ranks positive cells above negative cells. It does not mean 90.6% of predictions were correct.

| Test earthquake | M0 distance baseline | M1 six-feature model |
|---|---:|---:|
| Nepal, 2015 | 0.50 | 0.92 |
| Türkiye, 2023 | 0.57 | 0.86 |
| Noto, Japan, 2024 | 0.86 | 0.92 |

M1 scored higher on each of these three earthquakes. In grouped cross-validation over 163 training earthquakes, its mean ROC-AUC was 0.836, compared with 0.671 for M0.

**Slide 17. Limitations**

Three examples give limited evidence about other regions. Catalogue coverage varies, and a single epicentre does not capture the geometry of a long rupture. We also need separate checks on probability calibration. This is a research demonstration. Follow local authorities for official warnings.

**Slide 18. References**

USGS ComCat provides the earthquake records. The papers on this slide motivate our model comparison and possible future work on stress changes. The app bundles Leaflet for the map and uses Esri for the online background.

Ishan will now demonstrate the Nepal example.

## Ishan Raj, slide 19

### Before the session

Install Git and uv. From the directory where you want to keep the project, run the following commands. If you already have a project copy, open its root directory and start with `uv sync --locked`.

```bash
git clone https://github.com/Jayram-5787/aftershock-ai-forecast.git
cd aftershock-ai-forecast
uv sync --locked
uv run uvicorn aftershock.api.main:app
```

Open [the local application](http://127.0.0.1:8000). Complete the first installation while connected to the internet. Once installed, the three saved examples and Leaflet work offline. The Esri background and live USGS requests require a connection.

### Two-minute demonstration

1. Select **Nepal (Gorkha), 2015**. Explain that warmer colours indicate higher estimated probabilities. Blue dots show events from the first 24 hours.
2. Click a coloured cell. Compare M1 and M0, then point out the distance and nearby event counts.
3. Turn on **Observed aftershocks**. Green dots show later events. Look for a hit inside a highlighted area and a missed event outside it.
4. Switch to **M0 distance baseline**. Explain that cells at a similar distance receive similar scores. Switch back to **M1 learned** to see how local activity changes the map.
5. If live mode and internet access are available, enter `us7000pn9s` and press **Forecast**. This example uses the 2025 Myanmar earthquake, which falls outside the training years. If the request fails, continue with Türkiye or Noto.
6. Enter `hello` to show the ID validation message when live mode is enabled.
7. Finish by showing the GitHub repository and where to find the report and saved results.

## Questions from examiners

**Does the application predict the next mainshock?**

No. It starts with a known earthquake and estimates the probability of later M4+ events in nearby cells.

**How do you check for leakage?**

We apply a time cutoff, test that later events cannot change the features in a controlled example and keep earthquake groups separate during evaluation. Historical catalogue revisions can still affect retrospective estimates.

**Why use logistic regression?**

It provides a transparent comparison. Both models use the same algorithm, so we can measure what the additional inputs contribute relative to distance alone.

**Why did Türkiye have the lowest M1 score?**

The saved results establish the difference, but they do not explain its cause. One hypothesis is that treating a long rupture as a single point loses useful information. We could test that by adding rupture geometry.

**What does a ROC-AUC of 0.906 mean?**

For a randomly chosen positive cell and negative cell from the test set, M1 ranks the positive cell higher about 90.6% of the time, counting ties as half a win.

**Will a rebuild give exactly the same scores?**

The figures on slide 16 describe the saved build from 28 November 2026. The current grid code corrects how it assigns events near the international date line. A new run can also use revised USGS records. Report any new results separately.
