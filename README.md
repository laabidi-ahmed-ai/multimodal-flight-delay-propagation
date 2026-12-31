# ✈️ Multimodal Flight Disruption & Delay-Propagation Prediction

[![CI](https://github.com/laabidi-ahmed-ai/multimodal-flight-delay-propagation/actions/workflows/ci.yml/badge.svg)](https://github.com/laabidi-ahmed-ai/multimodal-flight-delay-propagation/actions/workflows/ci.yml)

**Predict whether a flight will be delayed, and whether that delay will spread to the same aircraft's next flight, by fusing flight records, weather text, radar images and aircraft rotations.**

> - **It predicts**, 2 hours before departure: the delay, the chance of a delay of 15+ minutes, and the delay of the aircraft's next flight.
> - **Test result** (1,181,748 flights of March–August 2026, scored once): mean absolute error (MAE) of 17.26 min, against 17.56 for XGBoost and 22.70 for a constant prediction; ROC-AUC 0.845. The gain over XGBoost is small (1.7 %).
> - **Built:** the data pipeline, the models, a local replay demo, an API that predicts one flight and explains it in a short text ([two Docker commands](#api), no data needed), and CI (linter, tests and a trial of the Docker image on GitHub at every push to `main`). **Still planned:** the explanations in the demo, a live mode and an online demo.

**Team project, individual part.** AeroGuard is a multimodal AI project for safer, more efficient and more sustainable aviation, by team **CoreSix** (ESPRIT, Deep Learning — Multimodal). This repository is the flight-delay part, designed and built by **Ahmed Laabidi**: data pipeline, models, evaluation, demo and API.

**Axis:** Operational Efficiency — operational disruption risk.

---

## Table of contents
- [The problem](#the-problem)
- [What this project does](#what-this-project-does)
- [Example: input and output](#example-input-and-output)
- [Modalities](#modalities)
- [Architecture](#architecture)
- [Data sources](#data-sources)
- [How the data is linked](#how-the-data-is-linked)
- [Methodology](#methodology)
- [Evaluation](#evaluation)
- [Results](#results)
- [Demo](#demo)
- [API](#api)
- [Tech stack](#tech-stack)
- [Repository structure](#repository-structure)
- [Notebooks in reading order](#notebooks-in-reading-order)
- [Getting started](#getting-started)
- [Roadmap](#roadmap)
- [Related work and contribution](#related-work-and-contribution)
- [Limitations](#limitations)
- [Responsible use](#responsible-use)
- [License and data terms](#license-and-data-terms)
- [Author](#author)

---

## The problem

One aircraft flies several flights per day:

```
MIA → ATL (lands 30 min late) → ATL → JFK (leaves late) → JFK → BOS (at risk)
```

When an inbound aircraft is late, its next departure is late too. One delay becomes many — this is **delay propagation**. Combined with weather (thunderstorms, wind, low visibility) and congestion, it drives disruptions that cost airlines money, strain crews and inconvenience passengers.

Most open delay-prediction projects use a single flat table. Real disruptions depend on **several kinds of information at once**: the schedule, the aircraft's earlier flights, the weather forecast, and the storms visible on radar.

---

## What this project does

For a flight, **2 hours before its scheduled departure**, the system predicts:

1. **Departure delay** in minutes
2. **Probability of a delay ≥ 15 minutes**
3. **Propagation** — the expected delay of the same aircraft's next flight

**Scope:** US domestic flights operated by US airlines, departing from 10 major hubs (ATL, ORD, DFW, DEN, LAX, JFK, CLT, LAS, PHX, SEA). Training on 2024–2025, testing on 2026.

---

## Example: input and output

**Input (for one flight)**

| Input | Example |
|---|---|
| Flight info | DL1234, ATL → JFK, scheduled 14:30 local (18:30 UTC), so predicted at 16:30 UTC |
| Previous flight of the same aircraft | MIA → ATL, departed 30 min late |
| Weather text (METAR / TAF), origin and destination | `KATL 151552Z 25015G28KT 2SM +TSRA BKN012` |
| Radar images, origin and destination | crops around Atlanta and New York |

**Output**

```
Flight DL1234 (ATL → JFK)
Predicted departure delay: ~40 min
P(delay ≥ 15 min): 0.80

Next flight of the aircraft (JFK → BOS)
Predicted departure delay: ~25 min
```

*(Illustrative values.)*

---

## Modalities

| # | Modality | Data type | Source | Encoder used | Compared with |
|---|---|---|---|---|---|
| 1 | Flight records | Table: 82 inputs, weather and radar numbers included | US BTS | MLP | XGBoost |
| 2 | Weather reports (origin + destination) | Text: METAR / TAF decoded into plain sentences | Iowa Environmental Mesonet | MiniLM sentence embeddings (frozen) | Raw coded text, parsed numbers |
| 3 | Radar crops (origin + destination) | Images: last 3 hourly frames | IEM NEXRAD mosaics | ResNet18 (frozen) | Small CNN, EfficientNet-B0, ConvNeXt-Tiny |
| 4 | Aircraft rotation | Sequence: up to 8 earlier legs | Built from BTS tail numbers | GRU | Rotation numbers in an MLP |

---

## Architecture

**Cross-attention fusion** is a small transformer here: each input (flight data, earlier legs, each weather text, each radar image) becomes one token, a learned summary token is added, and all tokens attend to each other (self-attention).

```mermaid
flowchart LR
    B["BTS flight records"] --> D["Gold table<br/>82 inputs"]
    M["METAR / TAF text"] -->|numbers| D
    X["Radar images"] -->|numbers| D
    B --> R["Earlier legs of<br/>the same aircraft"] --> G[GRU]
    M --> S["Decoded sentences"] --> L["MiniLM (frozen)"]
    X --> C["Crops around<br/>the airports"] --> N["ResNet18 (frozen)"]
    D --> T[MLP]
    T & G & L & N --> F["Cross-attention fusion"]
    D --> XG[XGBoost]
    F & XG --> A["Average of the two<br/>= production model"]
    A --> P["Saved predictions<br/>delay, chance of 15+ min,<br/>next flight's delay"]
    P --> U["Streamlit replay demo"]
    A --> V["API: one flight,<br/>its reasons in a short text"]
```

**Data pipeline (medallion architecture)**

```
Bronze (raw downloads) → Silver (cleaned, UTC, deduplicated) → Gold (one row per flight, all features)
```

---

## Data sources

All sources are free and public.

| Dataset | Content | Link | Update frequency |
|---|---|---|---|
| **BTS On-Time Performance** | Every US domestic flight: schedule, delays, delay causes, tail number | https://www.transtats.bts.gov/Tables.asp?QO_VQ=EFD | Monthly, published a few months later |
| **METAR** (IEM) | Hourly airport weather observations, raw text | https://mesonet.agron.iastate.edu/request/download.phtml | Near real time |
| **TAF** (IEM) | Airport weather forecasts, raw text (archive since 1996) | https://mesonet.agron.iastate.edu/request/taf.php | ~4 times per day |
| **NEXRAD radar mosaics** (IEM) | US radar composite every 5 minutes, georeferenced PNG | https://mesonet.agron.iastate.edu/docs/nexrad_mosaic/ | Every 5 minutes |
| **airportsdata** | Airport coordinates and time zones | https://pypi.org/project/airportsdata/ | Static |

Monthly BTS files can be scripted with:
```
https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{YEAR}_{MONTH}.zip
```

> Raw data is **not stored in this repository**. Scripts download it into a local folder set in `config.yaml`.

---

## How the data is linked

Every source is joined to the flight record through a shared **key**:

| Link | Key | Rule |
|---|---|---|
| Flight → aircraft rotation | Tail number, ordered by UTC departure (across midnight) | Same aircraft over continuous UTC time; a new chain starts when the ground time exceeds a threshold chosen from the data (gap between quick turnarounds and overnight stops) |
| Flight → METAR | Airport code (`ATL` → `KATL`) + time | Last observation **at or before** the prediction moment |
| Flight → TAF | Airport code + time | Latest forecast issued **at or before** the prediction moment, valid at departure |
| Flight → radar | Airport latitude/longitude + time | Image at or before the prediction moment, cropped around the airport |
| All | — | **All timestamps converted to UTC first** |

If an aircraft's next leg does not start where the previous one ended (e.g. an international leg missing from BTS), the chain is marked **broken** and not used for propagation.

---

## Methodology

### Prediction moment
`T_pred = scheduled departure − 2 hours`. **Every feature must be known at `T_pred`**, with one exception, the tail number: BTS gives the aircraft that really flew, not the one planned at that moment (see [Limitations](#limitations)).

### Leakage prevention
- Weather is taken from the last report and latest forecast available at `T_pred`, never later, with a safety margin: a METAR must be at least 10 minutes old, a TAF at least 5. A radar image is used only if it was already published.
- The previous leg's delay is used only if that leg had already departed by `T_pred`.
- BTS delay-cause columns (`LateAircraftDelay`, `WeatherDelay`, …) and the flight's own actual times are **never** used as inputs.
- **Time-based split only:** train 2024–2025 → validate early 2026 → test later 2026.
- Preprocessing is fitted on training data only.
- Automated tests check that no feature is timestamped after `T_pred`.

### Models
1. Naive baseline (known upstream delay)
2. XGBoost on tabular + parsed weather features
3. One deep encoder per modality (tabular, text, image, rotation)
4. Late, gated and cross-attention fusion, each with three outputs (delay, chance of 15+ min, next flight's delay)
5. Production model: the equal-weight average of XGBoost and the cross-attention fusion

---

## Evaluation

| Target | Metrics |
|---|---|
| Delay minutes | MAE (overall and on storm days) |
| Delay ≥ 15 min | ROC-AUC, precision, recall, F1, calibration |
| Next-leg delay | MAE |
| Operational value | Expected cost of missed delays and false alarms (stated cost assumptions + sensitivity analysis) |

**Ablation study:** the fusion model is retrained without each modality (text, radar, rotation) to measure what each one contributes.

**Error analysis:** storm vs. clear days, airport, time of day, turnaround buffer length, worst predictions reviewed one by one.

> Accuracy alone is misleading here: most flights are on time. Precision and recall are always reported.

---

## Results

**Phase 2 baselines, validation only** (January–February 2026, 333,366 hub departures; the test months are not used here: they are scored once, in notebook 06, and their results are in "Final results" below). Details: [docs/results.md](docs/results.md).

| Model | MAE (min) | ROC-AUC (delay ≥ 15 min) |
|---|---|---|
| Constant (training median / share late) | 18.4 | 0.500 |
| Naive (delay of the aircraft known at `T_pred`) | 19.6 | 0.706 |
| XGBoost (tabular + parsed weather + radar numbers) | 15.2 | 0.817 |

- Training on 2024 + 2025 vs 2025 only: MAE −0.05 min (95 % day-block interval [−0.07, −0.03]),
  so both years are kept (rule fixed in advance).
- Summer backtest (inside 2025): the weather inputs add +0.006 ROC-AUC overall and +0.012 on
  thunderstorm days.

**Phase 3: each modality alone, validation only.** Same flights, same small network for every
model, so the models differ only by their inputs. Weather models are also scored on a summer
window inside the training years (trained on 2024-01 → 2025-05, scored on June–August 2025),
because validation is winter and thunderstorms are rare in it.

| Model (one modality) | MAE (min) | ROC-AUC | Summer MAE (min) |
|---|---|---|---|
| Constant | 18.42 | 0.500 | 25.37 |
| Tabular MLP (the 82 inputs of XGBoost) | 15.13 | 0.817 | – |
| Rotation GRU (earlier legs of the aircraft) | 15.94 | 0.753 | – |
| Weather text: decoded METAR / TAF sentences (MiniLM) | 18.28 | 0.593 | 24.53 |
| Radar images (frozen ResNet18) | 18.36 | 0.573 | 24.61 |

- The tabular inputs carry most of the signal: the network matches XGBoost (15.13 vs 15.21 min).
- The aircraft's chain of earlier flights is the strongest modality after the tabular inputs.
- Weather alone explains little of a delay, a bit more in summer (text: −0.84 min vs the
  constant).
- Encoders were chosen by a rule written before the runs: frozen ResNet18 had a lower summer
  MAE than a small CNN, EfficientNet-B0 and ConvNeXt-Tiny; decoded sentences were kept over raw
  text, whose lead came mostly from the station id and report times, not from the weather.

**Phase 4, part 1: the fusion architecture, validation only.** One network sees all four
modalities; the tabular and rotation parts are trained end to end, text and radar come from the
frozen encoders above. During training a whole source (radar, or weather text: images and
numbers together) is hidden for 15 % of the flights, as in a real outage.

| Fusion (all modalities, seed 2026) | MAE (min) | ROC-AUC | Next-leg MAE (min) |
|---|---|---|---|
| Late fusion | 15.08 | 0.818 | 16.16 |
| Cross-attention | 15.05 | 0.818 | 16.16 |
| Gated | 15.07 | 0.818 | 16.16 |

- By the rule written before the runs, cross-attention replaces late fusion, narrowly: its gain
  (0.03 min) is about the size of the seed-to-seed spread.
- With all radar hidden on every validation flight (a simulated radar outage), the chosen model
  does not get worse (MAE 15.05 → 15.04).

**Phase 4, part 2: what each modality adds, and the production model, validation only.** The
chosen architecture was retrained with every combination of modalities, without destination
weather, and with whole sources removed (images and numbers together), at three seeds each.

| Fusion configuration (mean of 3 seeds) | MAE (min) | ROC-AUC | Next-leg MAE (min) |
|---|---|---|---|
| All modalities | 15.05 | 0.818 | 16.15 |
| Tabular + rotation (no weather text, no radar images) | 15.03 | 0.818 | 16.13 |
| Without rotation | 15.18 | 0.816 | 16.21 |
| No weather at all (no text, radar, or weather numbers) | 15.09 | 0.812 | 16.34 |
| Rotation + text + radar (no tabular inputs) | 15.80 | 0.782 | 16.70 |

- The tabular inputs and the aircraft's earlier legs carry the prediction; removing the earlier
  legs costs 0.13 min, beyond the luck of the days and of the training run.
- In winter (validation is January–February), the weather texts and radar images add nothing
  measurable; the parsed weather numbers add about 0.03 min. The summer test months may differ.

| Production candidate (validation) | MAE (min) | ROC-AUC | Next-leg MAE (min) |
|---|---|---|---|
| XGBoost (Phase 2) | 15.21 | 0.817 | 16.30 |
| Cross-attention fusion | 15.05 | 0.818 | 16.16 |
| XGBoost + compressed text and radar embeddings | 15.23 | 0.817 | 16.34 |
| **Average of XGBoost and the fusion** | **15.01** | **0.820** | **16.10** |

- By the rule fixed in advance, the equal-weight average of XGBoost and the fusion becomes the
  production model (MAE −0.20 min vs XGBoost, 95 % day-block interval [−0.22, −0.18]).
- Every model, file and alert threshold is frozen (SHA-256) before the test months are opened.

**Final results (test months, March–August 2026).** 1,181,748 hub departures on 184 days,
26.7 % of them late by 15 min or more. Every model was frozen with its alert thresholds before
the test months were opened, once; nothing was chosen on them. Fusion rows: seed 2026, the seed
every decision used. Recall / precision at the best-F1 threshold and cost per 1,000 flights at the
cheapest threshold, both frozen on validation.

| Model (test months) | MAE (min) | ROC-AUC | Recall / precision @15 | ECE | Storm-day MAE | Cost / 1,000 |
|---|---|---|---|---|---|---|
| Naive (delay of the aircraft known at `T_pred`) | 22.48 | 0.7229 | 0.80 / 0.39 | – | 34.23 | 121.4 |
| XGBoost (tabular + parsed weather + radar numbers) | 17.56 | 0.8422 | 0.69 / 0.61 | 0.0049 | 26.96 | 95.3 |
| Fusion — all modalities | 17.26 | 0.8435 | 0.70 / 0.61 | 0.0092 | 26.69 | 94.9 |
| Fusion — without text embeddings | 17.26 | 0.8435 | 0.72 / 0.60 | 0.0098 | 26.67 | 95.1 |
| Fusion — without radar images | 17.28 | 0.8433 | 0.71 / 0.60 | 0.0103 | 26.73 | 95.2 |
| Fusion — without destination weather | 17.32 | 0.8411 | 0.70 / 0.60 | 0.0097 | 26.76 | 96.1 |
| Fusion — without rotation | 17.44 | 0.8421 | 0.70 / 0.61 | 0.0103 | 26.91 | 95.4 |
| Fusion — tabular only | 17.45 | 0.8416 | 0.70 / 0.61 | 0.0115 | 26.94 | 95.5 |
| **Average of XGBoost and the fusion (production)** | **17.26** | **0.8450** | 0.70 / **0.62** | **0.0037** | **26.58** | **94.7** |

- **The production model beats XGBoost on the test months:** MAE −0.30 min (95 % day-block
  interval [−0.31, −0.29]), with better ranking, next leg (20.05 vs 20.33 min), calibration and
  cost, and a lower MAE and higher ROC-AUC in every month and at every hub. It is worse only on
  the largest delays in a few places (late flights at JFK, next legs that run late), and its MAE
  equals the fusion's alone.
- **What matters:** the tabular inputs and the aircraft's earlier legs. In summer the parsed
  weather numbers matter about four times more than in winter (removing every weather input
  costs 0.21 min, 0.72 on storm days); the text and image embeddings add nothing measurable.
- During the April 2026 radar outage the fusion, trained to cope with a missing source, is 0.52
  min below XGBoost.
- Details: [docs/results.md](docs/results.md) §19 and notebook 06 §4.

**Where it fails (test months).** The production model beats XGBoost in every month, at every
hub and at every time of day, and it is level with the fusion alone (+0.003 min). Its weak spots
are the flights where little is known 2 hours before departure: flights without a valid previous
leg (MAE 30.0 min vs 12.6 with a normal buffer), morning flights (ROC-AUC 0.785) and JFK (0.809).
The 1.8 % of flights that leave 3 hours late or more cause 26.5 % of the error. The model often
sees that they are at risk (it raises an alert, meaning 15+ min late, on 82 % of them, against
15.8 % of the on-time flights), but it cannot see how late they will be: its predictions stop
near one hour. The 20 worst flights left 26–73 hours late (18 of them American Airlines); 6 had
an alert, and none had an hour or more of delay already known. Radar helps on summer storm-day
afternoons through the radar numbers (+0.32 min when removed), not through the images. Details:
[docs/results.md](docs/results.md) §20 and notebook 07.

---

## Demo

### Demo (replay)

```bash
# with the environment activated (see Getting started)
python -m streamlit run app/streamlit_app.py
```

Pick a hub, a date of the test months (March–August 2026) and one of its flights. The page shows what the frozen production model predicted 2 hours before departure (chance of a 15+ min delay, coloured with the thresholds frozen on validation, the expected delay and the aircraft's next flight) next to what really happened, together with the weather text and radar images the model had at that moment. The next flight's delay was predicted for 66 % of the test flights only: those followed by a valid next flight of the same aircraft (same airport, at most 4 hours on the ground, flown). The app only reads saved results: nothing is trained or scored live. The first load takes about a minute and about 2.5 GB of memory. It needs the data folder and the saved Phase 4 results.

### Planned (Phases 5–6)

- **Explanations in the demo:** the reasons and the text of each prediction, which the API already gives
- **Live mode:** today's weather and radar, for a flight entered by the user
- **Map:** an aircraft's chain of flights, coloured by predicted delay
- **Online version** with a public link

---

## API

It predicts one flight from the facts known 2 hours before departure, and explains the prediction: its reasons, and a short text made from them.

### Run it with Docker

No data and no Python are needed. In a clone of this repository:

```bash
docker build -t aeroguard-api .
docker run --rm -p 8000:8000 aeroguard-api    # then open http://127.0.0.1:8000/docs
```

The build downloads the frozen models (143 MB) from the release [models-v1](https://github.com/laabidi-ahmed-ai/multimodal-flight-delay-propagation/releases/tag/models-v1) and stops if their SHA-256 is not the expected one. The image takes about 3 GB on disk. The service is ready when its log says `Application startup complete`. It runs on the CPU and does not call the internet, unless the caller asks for a text written by an LLM ([below](#the-text-and-the-llm)). The `/docs` page needs it too: the browser loads its display files from there.

At every push to `main`, the CI does the same trial on two machines, one with an Intel/AMD processor and one with an ARM processor (as in recent Macs): it builds this image, starts it without any network, sends the three example requests, compares the answers and the first reason of each with the known ones, and checks that each answer has its text.

### Run it without Docker

```bash
# with the environment activated (see Getting started)
python -m src.api.bundle              # once: gathers the frozen models in one folder (about 200 MB)
python -m uvicorn src.api.main:app    # then open http://127.0.0.1:8000/docs
```

The first command needs the saved Phase 4 results and writes the **bundle**, `<data_dir>/serving/`. Without these results, unpack the file of the release and give the path of its `serving` folder in the environment variable `AEROGUARD_BUNDLE`. The service reads nothing but the bundle, and refuses to start if one of its files is missing, changed or added.

### One call

With a ready-made request (a real flight of the validation period):

```bash
curl -s http://127.0.0.1:8000/examples/alert -o request.json
curl -s http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @request.json
```

Its answer (2 of the 8 reasons and 3 of the 16 facts are shown):

```json
{
  "flight": "UA 374 ORD → LAX",
  "departure_utc": "2026-02-07T20:40:00Z",
  "t_pred_utc": "2026-02-07T18:40:00Z",
  "expected_delay_min": 140.3,
  "chance_late_15_min": 0.982,
  "risk": "alert",
  "next_flight_delay_min": 76.9,
  "missing": [],
  "ignored": [],
  "explanation": {
    "text": "Seen 2 hours before departure, UA 374 from ORD to LAX has a 98 % chance of leaving 15 or more minutes late, with a typical delay of 140 min. The main reason is its aircraft: it is still on the ground for its previous flight, at least 120 min late. If its aircraft leaves LAX again within 4 hours, that next flight is expected to leave about 77 min late.",
    "written_by": "template",
    "note": null,
    "chance_xgboost": 0.9711,
    "chance_fusion": 0.9928,
    "warning": null,
    "base_log_odds": -1.225,
    "reasons": [
      {
        "group": "the aircraft's previous flights",
        "effect": "raises",
        "contribution": 4.024,
        "facts": {
          "previous leg of the aircraft": "still on the ground, at least 120 min late",
          "largest delay known on the chain": "+120 min"
        }
      },
      {
        "group": "airline and route",
        "effect": "raises",
        "contribution": 0.477,
        "facts": {
          "airline": "UA",
          "scheduled duration": "277 min",
          "origin airport": "ORD"
        }
      }
    ]
  },
  "facts": {
    "previous leg of the aircraft": "still on the ground, at least 120 min late",
    "planned ground time (buffer)": "78 min",
    "origin: departures already known 15+ min late": "20% of 86 departures"
  }
}
```

This flight really left 102 minutes late.

- **The request** holds raw facts: the schedule, the aircraft's earlier flights with their delays so far, five counts of flights at the two airports, METAR and TAF texts, radar images. Weather and radar are optional. What is later than `T_pred`, or cannot be read, is not used, and the answer says so (`ignored`).
- **The text** says the prediction, its main reasons and the next flight in 2 to 4 sentences (one more when the two models disagree). More about it below.
- **The reasons** (`reasons`) say which groups of facts raised or lowered the chance of leaving 15+ minutes late, strongest first. Each group comes with its strongest facts that push the same way, 3 at most. They explain XGBoost, half of the production average; the fusion, the other half, is not explained. A reason is what moved the model, not a proven cause of a delay.
- **How to read a contribution:** it is in log-odds, so +0.7 doubles the odds of leaving late and −0.7 halves them. When the two models are more than 0.2 apart (1.7 % of the validation flights), the answer carries a `warning`. A source that was not there is called missing, never read as good weather. The groups that count most: [docs/results.md](docs/results.md) §21.
- **A request that cannot be right gets a 422 error** saying which fact is wrong: for example, sent before `T_pred`, an origin that is not a hub, an impossible delay, a weather report of another airport or another time.
- **The same rules as in training:** a request goes through the code that built the training table. On 200 validation flights, the 79 inputs computed by the service were identical to that table (the 5 others are the counts given by the caller), and the predictions differed from the saved ones by at most 0.03 min and 0.0002 in chance.
- **Limits:** the caller provides every fact; nothing is downloaded. On the CPU of the author's PC, a prediction takes about 2 seconds and the service uses 1.3 GB of memory.

### The text and the LLM

The project's own code always writes the first sentence (the prediction) and the last one (the next flight). By default it also writes those in between, one for each main reason (`"written_by": "template"`): no key and no internet are needed. On request, an LLM words these reasons: `openai/gpt-oss-120b`, called through [Groq](https://console.groq.com/keys) with a key of your own. Copy `.env.example` to `.env`, write the key after `GROQ_API_KEY=` without quotes, then start the service with it and add `?llm=true`:

```bash
docker run --rm -p 8000:8000 --env-file .env aeroguard-api
curl -s "http://127.0.0.1:8000/predict?llm=true" -H "Content-Type: application/json" -d @request.json
```

If the variable already exists on the computer, `-e GROQ_API_KEY` replaces `--env-file .env`. Git ignores `.env` and its copies (`.env.local` ...), and they cannot enter the Docker image.

Without Docker, `.env` is not read. Give the key to the terminal that starts the service, in a way that does not leave it in the history of the commands:

```powershell
$env:GROQ_API_KEY = Read-Host "Groq key"        # PowerShell
```

```bash
read -rs GROQ_API_KEY; export GROQ_API_KEY      # Bash: paste the key, then Enter (nothing is shown)
```

- **The LLM never predicts.** It receives the reasons and may only change the words that link their facts. The numbers of the answer are the same with and without it.
- **What is sent to Groq:** the instruction, two invented examples, and one or two reasons with at most two facts each. No flight number, no predicted number, no weather report, no image.
- **Its sentences are checked by code before they are shown.** The words that hold the meaning of a fact are locked ("left 4 min early"): the LLM must copy them. A sentence is refused if it holds any other number, a word that is neither in its facts nor in a short list of ordinary words (an invented cause, another airport), a wrong direction, a wrong link between two reasons ("also", "but"), or a fact told about another flight.
- **When the LLM cannot be used** (no key, limit reached, no answer in 15 seconds, sentence refused, any error), the answer gives the project's own text, and `note` says why.
- **Measured on validation flights:** all 6,000 texts of the project's own code pass the check, and the 47,443 mistakes put in them on purpose are all refused. How many texts of the LLM are accepted is still to be measured on 60 new flights. The project's own text stays the default. Details: [docs/results.md](docs/results.md) §22.

---

## Tech stack

**Used today**
- **Data:** Python 3.12+, pandas, DuckDB (SQL), Parquet, pandera (data checks)
- **Models:** XGBoost, scikit-learn (metrics), PyTorch, torchvision, sentence-transformers, MLflow (tracking)
- **Explanations:** SHAP values, computed by XGBoost itself; a short text written by code; on request, an LLM (gpt-oss-120b through the Groq API) words its reasons, and code checks them
- **API:** FastAPI, uvicorn, Docker
- **Demo and code quality:** Streamlit, pytest, ruff, GitHub Actions (CI)

**Planned**
- **Online demo:** Hugging Face Spaces (hosting), pydeck (map)

---

## Repository structure

```
multimodal-flight-delay-propagation/
├── README.md               # this file
├── LICENSE
├── config.yaml             # data folders, airports, dates, split, T_pred offset
├── pyproject.toml          # ruff and pytest settings
├── requirements-api.txt    # packages of the API, pinned versions
├── requirements.txt        # the same, and those of the rest of the project
├── .env.example            # the two variables of the LLM, without a key
├── Dockerfile              # the API in a container
├── .dockerignore           # the only files the image may take from the repository
├── .github/workflows/      # CI: linter, tests that need no data, trial of the Docker image
├── docs/                   # project plan, results, data-quality report
├── notebooks/              # exploration, data quality, results
├── sql/                    # DuckDB SQL of the Silver, Gold and Phase 3 tables
├── src/
│   ├── ingest/             # download scripts (BTS, METAR, TAF, radar)
│   ├── transform/          # UTC conversion, cleaning, parsing, Silver and Gold tables
│   ├── features/           # rotation, traffic, holidays, weather text, radar images
│   ├── models/             # baselines, encoders, fusion, test scoring, error analysis
│   ├── explain/            # reasons of a prediction in 8 readable groups, the text, its check
│   └── api/                # API: one flight -> its prediction
├── app/                    # Streamlit replay demo
└── tests/                  # pytest: time, joins, leakage, metrics, models, API, texts
```

---

## Notebooks in reading order

Notebooks 04a to 07 never train a model. 04a reads the Silver and Gold tables; the others read saved
results (05 also reads the earlier flights of each aircraft, 07 the Gold rows of the test months).

| Notebook | What it answers |
|---|---|
| [01_explore_bts](notebooks/01_explore_bts.ipynb) | What do US flight delays look like, and how do aircraft chain their flights? |
| [02_explore_weather_radar](notebooks/02_explore_weather_radar.ipynb) | What do METAR, TAF and radar images contain, and can they be read reliably? |
| [03_pilot_join](notebooks/03_pilot_join.ipynb) | Can one flight be joined to all its sources without using the future? |
| [04a_data_quality](notebooks/04a_data_quality.ipynb) | Is the final dataset complete, consistent and free of leakage? |
| [04_baseline](notebooks/04_baseline.ipynb) | How well do simple rules and XGBoost predict delays? |
| [04b_training_period_comparison](notebooks/04b_training_period_comparison.ipynb) | Does a second year of training data help? |
| [05_unimodal_models](notebooks/05_unimodal_models.ipynb) | What does each modality predict on its own, and which encoders are kept? |
| [06_fusion_ablation](notebooks/06_fusion_ablation.ipynb) | Which fusion architecture, which modalities matter, which model goes to production, and how do the frozen models score on the test months? |
| [07_error_analysis](notebooks/07_error_analysis.ipynb) | Where does the production model fail on the test months, where does radar help, and what can be foreseen 2 hours before departure? |

---

## Getting started

```bash
# 1. Clone and install (Python 3.12+)
git clone https://github.com/laabidi-ahmed-ai/multimodal-flight-delay-propagation.git
cd multimodal-flight-delay-propagation
python -m venv .venv
# Windows: .venv\Scripts\activate    |   macOS/Linux: source .venv/bin/activate
# Linux without a GPU: install the CPU build of PyTorch first (command in requirements-api.txt)
pip install -r requirements.txt

# 2. Check the code, no data needed (about 3 minutes)
python -m pytest -m "not data"
```

To rebuild the dataset, set four paths in `config.yaml`, outside the repository (`data_dir`, `mlflow_tracking_uri`, `results_dir`, `phase3_dir`), then run in this order:

```bash
python -m src.ingest.download_bts
python -m src.ingest.build_station_list
python -m src.ingest.download_metar
python -m src.ingest.download_taf
python -m src.ingest.radar_needed_hours
python -m src.ingest.download_radar        # the longest step, can be resumed
python -m src.ingest.radar_publish_times
python -m src.transform.build_silver
python -m src.transform.build_gold
python -m src.models.train_baselines --experiment phase2_baselines --run-name main_2024_2025
```

Deep models: commands in the [project plan](docs/project_plan.md), section 10.

Storage: about **49 GB** of raw data (46 GB of it radar crops), 3 GB for Silver and Gold, and up to 40 GB for the deep models (caches and results).

---

## Roadmap

- [x] **Phase 1** — Explore flight, weather and radar data; join one flight end to end; time-handling tests
- [x] **Phase 2** — Bronze/Silver/Gold pipeline; data quality report; XGBoost baseline
- [x] **Phase 3** — Text, image and rotation encoders
- [x] **Phase 4** — Fusion models; ablation; every model frozen, then scored once on the test months; error analysis
- [ ] **Phase 5** — Streamlit demo *(a first replay version exists)*; CI *(done)*; API for one flight, with its Docker image *(done)*; reasons of each prediction with SHAP values *(done, in the API)*; written explanations, by code or by a checked LLM *(done, in the API)*; reasons and text in the demo
- [ ] **Phase 6** — Deployment; cloud architecture note; documentation; demo video; presentation

**Possible extensions:** GNN on rotations; monthly retraining with champion/challenger evaluation; additional airports.

---

## Related work and contribution

The closest work is **Aeolus: A Multi-structural Flight Delay Dataset** (Xu et al., NeurIPS 2025 — [arXiv:2510.26616](https://arxiv.org/abs/2510.26616), [code](https://github.com/Flnny/Delay-data)), which combines tabular data, flight chains and a flight network graph built from BTS and hourly weather.

This project extends that line of work by:
- adding **radar imagery** and **METAR/TAF weather text** as new modalities;
- building aircraft rotations from **real tail numbers**;
- enforcing a strict **operational prediction moment**: only observations and forecasts already published 2 hours before departure;
- measuring each modality's contribution through **ablation**.

---

## Limitations

- **US domestic data only.** International legs and foreign airlines are not covered; the method is designed to transfer to any airline's own data.
- **Labels arrive monthly.** BTS publishes delays a few months later, so retraining is monthly at best.
- **No air traffic control programmes.** Historical ground stops and ground delay programmes are not freely available.
- **Weather is not the main delay cause on most days.** Radar helps mostly on summer storm-day afternoons, through the radar numbers; the radar images add nothing measurable.
- **The size of very long delays cannot be foreseen 2 hours ahead.** Flights 3 hours late or more are 1.8 % of the test flights but 26.5 % of the error; the model raises an alert on 82 % of them, but its predictions stay near one hour.
- **The tail number carries some hindsight.** BTS gives the aircraft that really flew, so a swap decided after `T_pred` can show up as a broken link. Without the flights that show this pattern (6.4 %), the ROC-AUC is 0.835 instead of 0.845; the gain over XGBoost stays at 0.30 min.
- **Research prototype.** Not a certified operational system.

---

## Responsible use

- Predictions are **advisory**: operations staff keep decision authority.
- All data used is public and contains no personal information.

---

## License and data terms

- **Code:** MIT License (see `LICENSE`).
- **Models** (release [models-v1](https://github.com/laabidi-ahmed-ai/multimodal-flight-delay-propagation/releases/tag/models-v1)): MIT License for those trained here. The release also holds two encoders of other projects, unchanged, each under its own licence: MiniLM (Apache 2.0) and the ResNet18 of torchvision (BSD 3-Clause; trained on ImageNet, whose images are for non-commercial research and education).
- **Data:** the dataset is not redistributed here. The same release holds a very small part of it: three example requests (schedules and delays from BTS, weather texts and radar images from the Iowa Environmental Mesonet) and a table of airports (`airportsdata`). Each source keeps its own terms. Aeolus data, if used for comparison, is CC BY-NC 4.0.

---

## Author

**Ahmed Laabidi**, author of all the work in this repository (the flight-delay part of the AeroGuard team project).

GitHub: [@laabidi-ahmed-ai](https://github.com/laabidi-ahmed-ai)

