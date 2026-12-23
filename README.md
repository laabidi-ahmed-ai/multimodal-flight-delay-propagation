# ✈️ Multimodal Flight Disruption & Delay-Propagation Prediction

**Predict whether a flight will be delayed — and whether that delay will spread to the same aircraft's next flights — by fusing flight records, weather text, radar images and aircraft rotations, with plain-language explanations for operations teams.**

> 🚧 **Status: Phase 4 in progress (fusion and analysis).** Phases 1–3 are done: data pipeline, XGBoost baseline and one deep model per modality. Phase 4 chose, on validation, the fusion architecture and the production model, froze every model, then scored them all once on the test months (March–August 2026): the production model beats XGBoost there too. An error analysis on the test months shows where it still fails. Left in Phase 4: the final review. Demo link and full run instructions come in Phases 5–6.

Part of **AeroGuard**, a multimodal AI project for safer, more efficient and more sustainable aviation, by team **CoreSix** (ESPRIT, Deep Learning — Multimodal).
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
3. **Propagation risk** — the expected delay of the same aircraft's next flight

…and generates a short **explanation** an operations controller can read.

**Scope:** US domestic flights operated by US airlines, departing from 10 major hubs (ATL, ORD, DFW, DEN, LAX, JFK, CLT, LAS, PHX, SEA). Training on 2024–2025, testing on 2026.

---

## Example: input and output

**Input (for one flight)**

| Input | Example |
|---|---|
| Flight info | DL1234, ATL → JFK, scheduled 14:30 local |
| Previous flight of the same aircraft | MIA → ATL, departed 30 min late |
| Weather text (METAR / TAF), origin and destination | `KATL 151852Z 25015G28KT 2SM +TSRA BKN012` |
| Radar images, origin and destination | crops around Atlanta and New York |

**Output**

```
Flight DL1234 (ATL → JFK)
Predicted departure delay: ~40 min
P(delay ≥ 15 min): 0.80

Propagation:
  → Next leg JFK → BOS: high risk (~25 min)

Explanation:
  "The aircraft is already running late from Miami and a thunderstorm
   is forecast over Atlanta at departure time. The next flight to Boston
   is also likely to be delayed."
```

*(Illustrative values.)*

---

## Modalities

| # | Modality | Data type | Source | Encoder |
|---|---|---|---|---|
| 1 | Flight records | Tabular | US BTS | MLP / FT-Transformer (XGBoost as baseline) |
| 2 | Weather reports (origin + destination) | Text (coded METAR/TAF) | Iowa Environmental Mesonet | Pretrained language model (embeddings) |
| 3 | Radar crops (origin + destination) | Image (spatio-temporal with several frames) | IEM NEXRAD mosaics | CNN (ResNet18), ViT as comparison |
| 4 | Aircraft rotation | Sequence / graph | Built from BTS tail numbers | GRU (GNN as extension) |

---

## Architecture

```mermaid
flowchart LR
    A[BTS flight records] --> T[Tabular encoder]
    A --> R[Rotation builder<br/>per tail, continuous UTC time<br/>break at long ground time] --> G[GRU / GNN]
    M[METAR / TAF text] --> L[Language-model<br/>embeddings]
    X[Radar mosaics] --> C[Crop around airport] --> N[CNN ResNet18]
    T --> F[Cross-attention fusion]
    G --> F
    L --> F
    N --> F
    F --> O1[Delay minutes]
    F --> O2[P delay ≥ 15 min]
    F --> O3[Next-leg delay]
    O1 & O2 & O3 --> E[LLM explanation<br/>fact-checked]
    E --> API[FastAPI] --> UI[Streamlit demo]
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
`T_pred = scheduled departure − 2 hours`. **Every feature must be known at `T_pred`.**

### Leakage prevention
- Weather is taken from the last report and latest forecast available at `T_pred` — never later.
- The previous leg's delay is used only if that leg had already departed by `T_pred`.
- BTS delay-cause columns (`LateAircraftDelay`, `WeatherDelay`, …) and the flight's own actual times are **never** used as inputs.
- **Time-based split only:** train 2024–2025 → validate early 2026 → test later 2026.
- Preprocessing is fitted on training data only.
- Automated tests check that no feature is timestamped after `T_pred`.

### Models
1. Naive baseline (known upstream delay)
2. XGBoost on tabular + parsed weather features
3. One deep encoder per modality (text, image, rotation)
4. Late fusion and cross-attention fusion with multi-task heads
5. LLM layer that **explains** predictions (it never predicts); every number it writes is checked against the model output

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
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Pick a hub, a date of the test months (March–August 2026) and one of its flights. The page shows what the frozen production model predicted 2 hours before departure (chance of a 15+ min delay, coloured with the thresholds frozen on validation, the expected delay and the aircraft's next flight) next to what really happened, together with the weather text and radar images the model had at that moment. The app only reads saved results: nothing is trained or scored live. The first load takes about a minute and about 2.5 GB of memory. It needs the data folder and the saved Phase 4 results.

### Planned (Phases 5–6)

| Mode | What it shows |
|---|---|
| **Replay** | A real stormy day in 2026: predictions side by side with what actually happened (first version above) |
| **Live** | Today's real weather and radar, with a flight entered by the user |
| **Propagation map** | Interactive US map: an aircraft's chain of flights coloured from green to red as the predicted delay spreads |

Demo link: *coming soon*

---

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.11+ |
| Data processing | pandas / Polars, DuckDB, Parquet, Databricks Free Edition (Spark SQL, Delta Lake) |
| Data quality | pandera |
| Machine learning | XGBoost, scikit-learn |
| Deep learning | PyTorch, torchvision, Hugging Face Transformers, PyTorch Geometric (extension) |
| Experiment tracking | MLflow |
| Explainability | SHAP, LLM-generated briefings |
| Serving and demo | FastAPI, Streamlit, pydeck (interactive propagation map) |
| MLOps | Docker, GitHub Actions (CI), pytest, ruff, pre-commit |
| Deployment | Hugging Face Spaces (Azure as an option) |
| Project management | GitHub Projects |
| Extras (planned if time allows) | Power BI dashboard, Evidently drift reports, demo video |

---

## Repository structure

```
multimodal-flight-delay-propagation/
├── README.md               # this file
├── docs/project_plan.md    # detailed plan, coding rules and decisions log
├── LICENSE
├── config.yaml             # data_dir, airports, dates, T_pred offset
├── requirements.txt
├── notebooks/              # exploration, pilot join, experiments
├── src/
│   ├── ingest/             # download scripts (BTS, METAR, TAF, radar)
│   ├── transform/          # UTC conversion, cleaning, parsing, cropping, Gold table
│   ├── features/           # rotation, weather, traffic features
│   ├── models/             # baseline, encoders, fusion
│   ├── explain/            # SHAP, LLM briefing
│   └── api/                # FastAPI service
├── app/                    # Streamlit demo
├── tests/                  # pytest: time handling, joins, leakage, API
├── docs/                   # data quality report, results, architecture
├── Dockerfile
└── .github/workflows/      # CI
```

---

## Notebooks in reading order

Notebooks 04 to 07 only read saved results (07 also reads the Gold rows of the test months): they
never train a model.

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

*Run instructions will be finalised as the pipeline is built.*

```bash
# 1. Clone
git clone https://github.com/laabidi-ahmed-ai/multimodal-flight-delay-propagation.git
cd multimodal-flight-delay-propagation

# 2. Create a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate    |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 3. Set the data folder in config.yaml (outside the repo), e.g.
#    data_dir: C:/data/flight-delay

# 4. Download data, build the dataset, train (scripts in `src/ingest/`; next phases add the pipeline and training)
```

Planned approximate storage: **~40 GB** (radar national images are cropped in memory and not kept; only per-day files of 384×384 crops around each airport are stored, ~34 GB).

---

## Roadmap

- [x] **Phase 1** — Explore flight, weather and radar data; join one flight end to end; time-handling tests
- [x] **Phase 2** — Bronze/Silver/Gold pipeline; data quality report; XGBoost baseline
- [x] **Phase 3** — Text, image and rotation encoders
- [ ] **Phase 4** — Fusion models; ablation; error analysis *(in progress: on validation, cross-attention chosen, ablation done, production model = average of XGBoost and the fusion, every model frozen; the test months scored once; error analysis done; next: final review)*
- [ ] **Phase 5** — SHAP; LLM explanations; API; Streamlit demo; Docker; CI
- [ ] **Phase 6** — Deployment; cloud architecture note; documentation; demo video; presentation

**Possible extensions:** GNN on rotations; monthly retraining with champion/challenger evaluation; additional airports.

---

## Related work and contribution

The closest work is **Aeolus: A Multi-structural Flight Delay Dataset** (Xu et al., NeurIPS 2025 — [arXiv:2510.26616](https://arxiv.org/abs/2510.26616), [code](https://github.com/Flnny/Delay-data)), which combines tabular data, flight chains and a flight network graph built from BTS and hourly weather.

This project extends that line of work by:
- adding **radar imagery** and **METAR/TAF weather text** as new modalities;
- building aircraft rotations from **real tail numbers**;
- enforcing a strict **operational prediction moment** using forecasts rather than observations;
- measuring each modality's contribution through **ablation**;
- delivering predictions with **fact-checked LLM explanations** in a **deployed product**.

---

## Limitations

- **US domestic data only.** International legs and foreign airlines are not covered; the method is designed to transfer to any airline's own data.
- **Labels arrive monthly.** BTS publishes delays a few months later, so retraining is monthly at best; live mode uses today's weather with a user-entered flight.
- **No air traffic control programmes.** Historical ground stops and ground delay programmes are not freely available.
- **Weather is not the main delay cause on most days.** Radar helps mostly on summer storm-day afternoons, through the radar numbers; the radar images add nothing measurable.
- **The size of very long delays cannot be foreseen 2 hours ahead.** Flights 3 hours late or more are 1.8 % of the test flights but 26.5 % of the error; the model raises an alert on 82 % of them, but its predictions stay near one hour.
- **The tail number carries some hindsight.** BTS gives the aircraft that really flew, so a swap decided after `T_pred` can show up as a broken link. Without the flights that show this pattern (6.4 %), the ROC-AUC is 0.835 instead of 0.845; the gain over XGBoost stays at 0.30 min.
- **Research prototype.** Not a certified operational system.

---

## Responsible use

- Predictions are **advisory**: operations staff keep decision authority.
- Explanations are generated only from model outputs and verified facts; numbers are checked automatically.
- All data used is public and contains no personal information.

---

## License and data terms

- **Code:** MIT License (see `LICENSE`).
- **Data:** not redistributed here. Each source keeps its own terms (BTS, Iowa Environmental Mesonet, `airportsdata`). Aeolus data, if used for comparison, is CC BY-NC 4.0.

---

## Author

**Ahmed Laabidi** 
GitHub: [@laabidi-ahmed-ai](https://github.com/laabidi-ahmed-ai)

