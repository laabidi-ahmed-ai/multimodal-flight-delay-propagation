# AeroGuard - project plan and decisions
**Project:** AeroGuard · Team CoreSix · Deep Learning Multimodal
**Axis:** Operational Efficiency (operational disruption risk)
**Duration:** 6 phases. The next phase starts as soon as the exit criteria of the current one are met.

> The detailed plan of the project: objective, data, rules, phases and the decisions log (§23). The public-facing presentation is `README.md`. Section numbers are stable: §23 is always the decisions log. Numbers 15, 18 and 20 are missing on purpose: the code and the documents refer to sections by number, so the other sections kept theirs.
>
> **Status (December 2026):** phases 1 to 4 are done. Phase 5 has started: the replay demo, the API with its Docker image, the reasons of each prediction and their written explanation in its answer, and the CI exist. The explanations in the demo, the live mode, the map and the online version are planned, not built.

---

## Table of contents
- [1. The objective](#1-the-objective)
- [2. The final product: input → output](#2-the-final-product-input--output)
- [3. The modalities](#3-the-modalities)
- [4. Data sources](#4-data-sources)
- [5. How the data links together](#5-how-the-data-links-together)
- [6. Scope](#6-scope)
- [7. Tech stack](#7-tech-stack)
- [8. Repository structure](#8-repository-structure)
- [9. Golden rules (non-negotiable)](#9-golden-rules-non-negotiable)
- [10. The plan, phase by phase](#10-the-plan-phase-by-phase)
- [11. Data tricks checklist](#11-data-tricks-checklist)
- [12. Evaluation protocol](#12-evaluation-protocol)
- [13. LLM layer rules](#13-llm-layer-rules)
- [14. MLOps](#14-mlops)
- [16. Risks and fallbacks](#16-risks-and-fallbacks)
- [17. Priorities: Must / Should / Could](#17-priorities-must--should--could)
- [19. Glossary](#19-glossary)
- [21. Coding rules for this repository](#21-coding-rules-for-this-repository)
- [22. Related work and our contribution](#22-related-work-and-our-contribution)
- [23. Decisions log](#23-decisions-log)

---

## 1. The objective

### In one sentence
Predict whether a flight will be delayed, and whether that delay will spread to the same aircraft's next flight, by fusing flight records, weather text, radar images and the aircraft's rotation chain. The API explains each prediction in plain language.

### Summary
| Axis | Objective | What it brings | Technologies |
|---|---|---|---|
| Operational Efficiency | Multimodal prediction of delays and their propagation | Anticipates a flight's delay and its domino effect on the aircraft's next flight by combining flight data, weather and radar images, and explains each prediction in a short text | Multimodal deep learning (cross-attention fusion), CNN on radar images, GRU on aircraft rotations, sentence embeddings of METAR/TAF texts, XGBoost (baseline and half of the production average) |

### Why delays spread (the core idea)
One aircraft flies several legs per day:

```
MIA → ATL (arrives 30 min late) → ATL → JFK (leaves late) → JFK → BOS (at risk)
```

A late inbound aircraft makes the next departure late. One delay becomes many. This is **delay propagation**.

### Geographic scope
- **United States only, domestic flights operated by US airlines** (BTS reporting carriers: Delta, American, United, Southwest, Alaska, JetBlue, Spirit, Frontier, regional partners such as SkyWest; check `Reporting_Airline` for the exact list per year).
- **Not included:** international flights (even by US airlines) and foreign airlines.
- Why: the US is the only source found with open, flight-by-flight delays **and** aircraft tail numbers. The method transfers to any airline with its own data.

### Why it matters
- Delays cost airlines money (crew, compensation, missed connections, fuel).

---

## 2. The final product: input → output

### Who it is for
An airline operations controller.

### Interface
The replay demo (`app/streamlit_app.py`) works this way today:
1. Choose an **airport + date**.
2. See the list of flights, coloured by the chance of a delay of 15+ min: green (low), orange (watch), red (alert).
3. Select a flight to see its predicted delay and the predicted delay of the aircraft's next flight, next to what really happened.

The API also gives the reasons of a prediction (step 5.1) and a short text made from them (step 5.2). The demo does not show them yet (step 5.4).

### Model input (for one flight)
| Input | Example |
|---|---|
| Flight info | DL1234, ATL → JFK, scheduled 14:30 local |
| Previous flight of the same aircraft | MIA → ATL, departed 30 min late |
| Weather text (METAR/TAF) — **origin and destination** | ATL: "heavy thunderstorm, gusts 28 kt, low clouds"; JFK: TAF valid at arrival time |
| Radar images — **origin and destination** | crops around ATL and JFK at `T_pred` |

### Model output
```
Flight DL1234 (ATL → JFK)
Predicted departure delay: ~40 min
P(delay ≥ 15 min): 0.80

Propagation:
  → Next leg JFK → BOS: ~25 min

Explanation (in the answer of the API):
  "DL 1234 from ATL to JFK has an 80 % chance of leaving 15 or more minutes
   late, with a typical delay of 40 min. The main reason is its aircraft: it
   is in the air on its previous flight, which left 30 min late. The weather
   at ATL also raises the chance, with a thunderstorm forecast at departure
   time. The aircraft's next flight is expected to leave about 25 min late."
```

### Prediction targets
1. **Departure delay in minutes** (regression)
2. **Delayed ≥ 15 min** yes/no (classification)
3. **Next-leg delay** of the same aircraft (propagation)

### Demo modes
| Mode | What it shows | Status |
|---|---|---|
| **Replay** | Any day of the test months (March–August 2026), stormy days included: the model's predictions next to what actually happened | Built (runs locally) |
| **Live** | Today's real weather and radar plus a flight the user types in | Planned |

> Live mode needs the user to type the flight, because free real-time flight schedules and statuses are limited. A real airline would plug in its own feed.

---

## 3. The modalities

| # | Modality | Data type | Source | Encoder used | Compared with |
|---|---|---|---|---|---|
| 1 | Flight records | **Table**: 82 inputs, weather and radar numbers included | BTS | MLP | XGBoost |
| 2 | Weather reports (origin + destination) | **Text**: METAR / TAF decoded into plain sentences | METAR / TAF | MiniLM sentence embeddings (frozen) | Raw coded text, parsed numbers |
| 3 | Radar crops (origin + destination) | **Image**: the last 3 hourly frames | IEM radar mosaics | ResNet18 (frozen) | Small CNN, EfficientNet-B0, ConvNeXt-Tiny |
| 4 | Aircraft rotation | **Sequence**: up to 8 earlier legs | Built from BTS (tail number) | GRU | Rotation numbers in an MLP |

**Fusion:** cross-attention, compared with late and gated fusion. It is a small transformer here: each input becomes one token, a learned summary token is added, and all tokens attend to each other (self-attention).

The rotation chain comes from the same flight records: it is the **structural** part of the model, not a separate source.

---

## 4. Data sources

All free.

| Dataset | Content | Link | Updated | Main fields |
|---|---|---|---|---|
| **BTS On-Time Performance** | One row per US domestic flight | Page: https://www.transtats.bts.gov/Tables.asp?QO_VQ=EFD · Fields: https://transtats.bts.gov/DatabaseInfo.asp?QO_VQ=EFD · Monthly ZIP: `https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{YEAR}_{MONTH}.zip` | Monthly, published a few months later (**not live**) | `FlightDate`, `Reporting_Airline`, `Flight_Number_Reporting_Airline`, `Tail_Number`, `Origin`, `Dest`, `CRSDepTime`, `DepTime`, `CRSArrTime`, `ArrTime`, `DepDelay`, `ArrDelay`, `DepDel15`, `LateAircraftDelay`, `WeatherDelay`, `NASDelay`, `CarrierDelay`, `Cancelled`, `Diverted` |
| **METAR** (observed weather) | Hourly airport weather reports, raw text | Page: https://mesonet.agron.iastate.edu/request/download.phtml · Script: `https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?help` | Near real time | station, time (UTC), raw METAR |
| **TAF** (forecasts) | 24–30 h airport forecasts, raw text, archive since 1996 | Page: https://mesonet.agron.iastate.edu/request/taf.php · Script: https://mesonet.agron.iastate.edu/cgi-bin/request/taf.py?help | ~4 times/day | station, issue time, valid period, raw TAF |
| **Radar mosaics** | US radar image every 5 min | Docs: https://mesonet.agron.iastate.edu/docs/nexrad_mosaic/ · Archive: `https://mesonet.agron.iastate.edu/archive/data/YYYY/MM/DD/GIS/uscomp/` | Every 5 min | `n0r_YYYYMMDDHHMM.png` / `n0q_...png` + `.wld` (coordinates), UTC, EPSG:4326 |
| **airportsdata** (Python) | Airport lat/lon + time zone | https://pypi.org/project/airportsdata/ | Static | `iata`, `icao`, `lat`, `lon`, `tz` |
| *(optional, not used)* FAA registry | Tail number → aircraft model / Mode S code | https://registry.faa.gov/database/ReleasableAircraft.zip | Daily | N-number, model, Mode S hex |

**TranStats reliability:** TranStats has had outages (e.g. a database recovery in June 2026).

**Fallbacks if TranStats is unavailable** (not needed; these copies cover earlier years only):
- Kaggle 2018–2022: https://www.kaggle.com/datasets/robikscube/flight-delay-dataset-20182022
- Kaggle 2023: https://www.kaggle.com/datasets/bordanova/2023-us-civil-flights-delay-meteo-and-aircraft

**Known limits:**
- BTS cause columns are only filled for delays ≥ 15 min.
- IEM rate limits: about **1 request/second per IP**; a request **without specific stations is capped at 24 hours** of data; since January 2026 a single request is capped at **1,000 station-years**. Always query **station by station**.
- Radar `n0q` files are ~2–5 MB each; `n0r` ~0.3 MB. `n0q` hourly for Jan 2024 → Oct 2026 (~25,000 images) would take ~45–115 GB as national images, too much for a disk budget of 120 GB. **Policy: keep `n0q` (high quality) but only as crops**, at full native resolution, so quality is unchanged. The raw folder takes **49 GB** (radar crops 46 + TAF 1.4 + METAR 1.0 + BTS 0.9); with the tables, caches, models and results, everything takes about **90 GB**.
- Crop size: **384 px** (384 px × 0.005° ≈ 213 km north–south, ≈ 178 km east–west at ATL (longitude degrees shrink with latitude)); the airport is at pixel **(192, 192)**. Crops can be shrunk later, never enlarged without re-downloading. `download_radar` stops if an existing `.npz` holds crops of another size (old files must be deleted, never mixed).
- Only crop what flights need: the 10 hubs at every hour, and destination airports at the hours used by flights (`T_pred` and the 2 hours before). Crops are cut **in memory while downloading**: national images are never saved (except `keep_national_days` in `config.yaml`), and crops are stored as **one compressed `.npz` per day**, not millions of small PNG files. The US composite covers the **contiguous US only**: Alaska/Hawaii/Puerto Rico destinations have no radar crop (listed in `skipped_airports.txt`; the model must handle a missing image).
- **Radar crop padding:** a crop that reaches beyond the edge of the national image is filled with **255** there, not 0. In `n0q`, 0 = no echo (no rain), so 0-padding would turn "no data" into "clear sky"; 255 would be 95.0 dBZ (`255 × 0.5 − 32.5`), which never occurs in real weather, so it is reserved for "outside the image". Mask `== 255` before converting to dBZ.
- **Radar grid check:** `download_radar` reads the day's first available hourly `.wld` (00:00, then 01:00, …) and stops if it differs from `radar.expected_wld` in `config.yaml` (n0q: 0.005° pixels, upper-left −126.0, 50.0; checked on 2024-01-01, 2025-07-15, 2026-10-27). It also stops if a national PNG is not `radar.expected_shape` = 5400 × 12200 pixels (27° / 0.005 × 61° / 0.005). `missing_files.txt` / `skipped_airports.txt` are merged with earlier runs and saved after each day.
- **Radar resume is incremental:** a day counts as done only if its `.npz` holds **every** crop key needed now (from `radar_needed_hours.parquet`), not counting PNGs listed in `missing_files.txt` (404 on the server) and airports in `skipped_airports.txt`. Otherwise the script fetches only the missing hours and saves the merged `.npz` atomically. Example: 2026-09-01 is first saved with hub hours only; when BTS September is published (rerun `radar_needed_hours`, then `download_radar`), its destination crops are added instead of the day being skipped forever. `radar_needed_hours --month` writes `radar_needed_hours_<YYYY_MM>.parquet`, never the full file (a one-month list would make `download_radar` save near-empty days as finished).
- Not available for free (do not plan on them): historical FAA ground stops / ground delay programs (public page keeps only ~14 days; full history in FAA ASPM, which requires an FAA account), NOTAM history (no clean free bulk archive), and any open flight-by-flight delay dataset for Tunisia or Europe comparable to BTS.
- Data is US-only. The method is general.

---

### Where the work happens
- **Everything runs on one PC:** the raw downloads and every table live in `data_dir` (Parquet).
- **Silver and Gold are built with DuckDB and Python:** each set-based transformation is one SQL file, tested on one month first. Building the 32 months takes about 45 minutes; the build logs add up to about 90 minutes, because several parts run at once.
- **The deep models are trained on the PC's GPU** (RTX 3050, 6 GB). Every run is tracked in **MLflow** (local files).
- **Databricks, Spark and Delta were not used:** one PC was enough. An optional test is planned: a few Gold SQL steps for one month (July 2025) run in Spark SQL and compared with the local tables. Where the engines differ (e.g. `ASOF JOIN` in DuckDB vs. `ROW_NUMBER` in Spark), both variants must give the same rows.

### How to download (scripts in `src/ingest/`)
Run from the repo root, inside the virtual environment. All scripts read `config.yaml`, write to `<data_dir>/raw/`, skip files already downloaded (resumable) and print what is missing.

| Order | Command | Output |
|---|---|---|
| 1 | `python -m src.ingest.download_bts --start 2025-07 --end 2025-07` (test) then `python -m src.ingest.download_bts` | `raw/bts/bts_YYYY_MM.zip` |
| 2 | `python -m src.ingest.build_station_list` | `raw/stations.csv` (hubs + all destinations: IATA, ICAO, lat, lon, tz) |
| 3 | `python -m src.ingest.download_metar --hubs-only` (test) then without the flag | `raw/metar/<IATA>.csv` |
| 4 | `python -m src.ingest.download_taf --hubs-only` (test) then without the flag | `raw/taf/<ICAO>.csv` |
| 5 | `python -m src.ingest.download_radar --test-day 2025-07-15` (test: hubs only, national images kept to inspect) | `raw/radar_national/2025/07/15/` + `raw/radar_crops/2025/07/20250715.npz` |
| 6 | `python -m src.ingest.radar_needed_hours` | `raw/radar_needed_hours.parquet` (hubs every hour + destinations at the hours flights need) |
| 7 | `python -m src.ingest.download_radar` (full, overnight, resumable; optional `--start/--end YYYY-MM-DD` to download in slices; default end = day after the last BTS month on disk, not today) | `raw/radar_crops/YYYY/MM/YYYYMMDD.npz` — keys `<IATA>_<YYYYMMDDHH>`, 384×384 uint8 raw palette values |
| 8 | `python -m src.ingest.radar_publish_times` (text listings only, one request per day ≥ 1.2 s apart, ~35 min for the whole period, resumable; optional `--start/--end YYYY-MM-DD`; same default range as `download_radar`) | `raw/radar_publish_times.parquet` — `stamp_utc`, `published_utc` (listed minute in UTC + 59 s), `listing_local`; failed days in `raw/radar_publish_times_failed.txt` |

Notes:
- METAR station ids on IEM are **not always the IATA code**. Alaska/Hawaii/Puerto Rico/Virgin Islands need the ICAO code (`PANC`, `PHNL`, `TJSJ`; `ANC` returns nothing). Airports whose FAA id differs from the IATA code need the FAA/ICAO id: AZA→IWA, CLD→CRQ, FCA→GPI, HHH→HXD, MQT→SAW, SCE→UNV, YUM→NYL. `download_metar` therefore tries, per station: `weather_station_ids` override (`config.yaml`) → ICAO → FAA id (`airportsdata` `lid`) → IATA, keeps the first id with data, and records it in `raw/metar/_station_ids_used.csv`. TAF uses 4-letter ICAO ids (`KATL`). ICAO codes come from `airportsdata`, never by prefixing `K`.
- BTS ZIPs may contain a readme next to the CSV: open the `.csv` member explicitly.
- TAF service parameters (from the IEM form's curl example): `year1, month1, day1, hour1, minute1, year2, …, tz=UTC, fmt=comma`; the script tries `KATL` then `ATL`. Some small airports issue no TAF: that is normal. Stations with no data are listed in `raw/metar/_no_data.txt` and `raw/taf/_no_data.txt`.
- Radar missing images: `http_get` returns `None` only on a 404 (the image does not exist on the server, so retrying is useless); it is listed in `missing_files.txt` and the day is saved without it. Network/server errors raise after the retries instead: the run stops before that day's `.npz` is written, so the day is redone from scratch on restart.

**Checked during setup:** BTS ZIP (CSV ~26 MB compressed + `readme.html`), METAR, TAF form and radar PNG all download.

**Raw-data gotchas seen in the files:**
- **Never open and save BTS CSVs in Excel.** Excel turns `"0659"` into `659` and breaks times. Read with pandas, and read time columns (`CRSDepTime`, `DepTime`, `CRSArrTime`, `ArrTime`, `WheelsOff`, …) **as strings**.
- `FlightDate` appears as `YYYY-MM-DD` in the data (the readme says `yyyymmdd`): parse explicitly and check.
- METAR: some reports are corrections (`COR`) → keep the corrected version, drop the original; a trailing `$` means the station needs maintenance (keep, but note it); specials (`SPECI`, e.g. at 20:46) appear between hourly reports.
- Thunderstorm info can appear in the remarks (`TS`, `CB`, `LTGICCG`, `TSB50`), not only in the main weather group: parse remarks too.
- TAF files have **one row per forecast group** (`FM`, `TEMPO`, …), not one per TAF; `valid` = issue time, `fx_valid`/`fx_valid_end` = period of that group. KATL shows ~12.6 distinct issue times/day (routine TAFs: 4/day): **check duplicates vs. amendments with `product_id` / `is_amendment`** before choosing "latest TAF issued ≤ `T_pred`". Read `is_amendment` with an **explicit dtype** (pandas reports mixed types).
- **Airport codes can change over time** (Palm Beach: `PBI` → `DJT` in BTS from Aug 2026, same `AirportID` 14027). Map renamed codes with `airport_aliases` in `config.yaml` (used by `build_station_list`), and in Silver identify airports by the stable BTS `OriginAirportID` / `DestAirportID`, not by the 3-letter code. `radar_needed_hours` applies the same aliases to `Dest`.
- **IEM can answer with a valid CSV that has only a header line** (unknown station id, no data). Treat it as **missing**, never as a successful download: the scripts do not save it and list the station in `_no_data.txt`.
- **The Palm Beach rename is handled differently per source on IEM:** the METAR history was **moved** to `DJT` (`PBI`/`KPBI` return nothing, even for 2025); the TAF archive is **split**: `KPBI` until ~2026-07-09, `KDJT` after. `weather_station_ids` in `config.yaml` (`PBI: {metar: [DJT], taf: [KPBI, KDJT]}`) handles it; the two TAF ids are kept as **two raw files** (`KPBI.csv`, `KDJT.csv`) and merged in Silver (dedupe the overlap, keep the original `station` column).
- **Incomplete weather coverage:** METAR for `WYS` (West Yellowstone, seasonal) starts 2024-04-29; `ROW` (Roswell) ends 2026-10-15 (station outage). **No TAF** for 8 airports: BLV, BQK, GRK, HHH (KHXD), MVY, SHD, VPS, YUM (KNYL), small or military/joint-use fields. The model must handle a missing TAF (like a missing radar crop).
- **The "Last modified" column of the IEM archive listing is Iowa local time**, not UTC (America/Chicago: CDT = UTC−5 in summer, CST = UTC−6 in winter; to the minute; two formats: `30-Jun-2025 18:58` and `2026-11-24 04:18`). The HTTP `Last-Modified` header is GMT and confirms it: `n0q_202507011700.png` is listed `01-Jul-2025 11:58` and was written at 16:58:23 UTC. Images are written **~1.5 min before their stamp**; a few were (re)generated hours later after an IEM outage (34 hourly images, up to 24 h late). `raw/radar_publish_times.parquet` (`python -m src.ingest.radar_publish_times`) holds the publication time of every image; Gold drops a frame written after `T_pred` − margin.
- **METAR remark `FIBI`** ("filed but impracticable to transmit"): the report was not transmitted on time (filed later), so its real arrival time is unknown and it may not have existed at `T_pred`. 13,002 readable reports in Silver (7,462 normal + 5,540 IEM backfill copies, 2023-12-30 → 2025-10-17). Kept in Silver; **never used as an input** (Gold skips them like an unreadable report, §23).

## 5. How the data links together

Joining two sources needs a label present in both: the **key**.

```
                    ┌──────────────────────────────┐
                    │   FLIGHT ROW (BTS)            │
                    │   DL1234 · ATL→JFK · N123DL   │
                    └──────────────┬───────────────┘
        ┌──────────────────┬───────┴────────┬────────────────────┐
        │                  │                │                    │
 tail no. + UTC time  airport code + time   airport lat/lon + time   (optional) tail number
        │                  │                │                    │
        ▼                  ▼                ▼                    ▼
 previous / next     METAR + TAF       radar crop           FAA registry
 legs (rotation)     (ATL → KATL)      around ATL           (aircraft type)
```

| Link | Key | Rule |
|---|---|---|
| Flight → rotation | `Tail_Number`, ordered by UTC departure (across dates) | Same aircraft; new chain when the ground time exceeds the threshold chosen from the data (`chain_break_ground_time_hours`) or the link is broken |
| Flight → METAR | `Origin` → ICAO (`ATL` → `KATL`) + time | **Last report at or before the prediction moment** |
| Flight → TAF | ICAO + time | **Latest forecast issued at or before the prediction moment**, valid at departure time |
| Flight → radar (origin) | Origin lat/lon + time | Image at or just before `T_pred`, cropped around the origin |
| Flight → radar (destination) | Destination lat/lon + time | Image at or just before `T_pred`, cropped around the destination |
| Flight → destination weather | `Dest` → ICAO + time | Last METAR at or before `T_pred`; latest TAF issued at or before `T_pred`, **valid at scheduled arrival** |
| **Everything** | — | **All times converted to UTC first** |

**Rotation across midnight:** build chains per `Tail_Number` over **continuous UTC time** (not limited to one `FlightDate`), so late-evening flights and red-eyes stay linked to the next morning's leg when the ground time is short. Long ground times (overnight parking, maintenance, days off schedule) end the chain via the rule below. Useful features: `ground_time_before` (planned buffer), `hours_since_previous_arrival`, `is_first_leg_of_chain`.

**Broken-chain rule:** sort each tail number's legs by UTC departure. A link between two consecutive legs is valid only if (1) `next.Origin == previous.Dest`, (2) next departure is after previous arrival, and (3) the ground time is **below the threshold chosen from the data** (see "Aircraft ground time" below; not a fixed 12 h). Otherwise the chain is **broken** there (international leg missing from BTS, aircraft swap, data error, missing/blank tail number) → start a new chain segment, set `has_previous_leg = False` (previous-leg features empty), and exclude that pair from the next-leg (propagation) target. Log and report the share of broken links (about one hub departure in four, mostly stops of more than 4 h). Tests: `test_link_*` in `tests/test_joins.py` (airport mismatch, long ground time, cancelled, diverted, overlapping legs).

**Aircraft ground time (overnight, maintenance, swaps):**
- Aircraft have no "rest days", but they park **overnight** (several hours) and leave service for **maintenance** (light checks often overnight; heavy checks for days or weeks). Airlines also **swap aircraft** when one is late or broken.
- Consequence: a delay mostly propagates **within the same operating day**; a long overnight stop usually absorbs it.
- **Choose the "new chain" threshold from the data** (Phase 1, step 1.2): plot the distribution of ground times between consecutive legs of the same tail. Expect two groups: short turnarounds (under ~2 h) and overnight stops (many hours). Put the break threshold between them instead of a fixed 12 h, and document the choice.
- Chain on tail number + ground-time gap (not only `FlightDate`), so late-evening flights that cross midnight are handled correctly.
- **Extra checks that use the flight/delay columns themselves:**
  - **Linking uses scheduled times** (`CRSDepTime`, `CRSArrTime`), which are known in advance, so building the chain itself causes no leakage.
  - **But the tail number is the aircraft that really flew**, not the one planned at `T_pred`: an aircraft swap decided after `T_pred` shows up as an **overlapping** link (scheduled buffer < 0) or an **airport-mismatch** link. Those details (the break reason of a broken link and its scheduled buffer) are therefore **analysis only** (`aux_prev_break_reason_sched`, `aux_buffer_min_sched`); the inputs only see `broken link`, and `x_buffer_min` exists on valid links only (§23).
  - **Cancelled leg** (`Cancelled = 1`): the plane did not fly it, so the next leg cannot inherit from it → break the chain at that leg (and never use a cancelled leg as a label).
  - **Diverted leg** (`Diverted = 1`): the plane ended at another airport → break the chain after it.
  - **Impossible actual timing** (an idea, not implemented): if the next leg's actual departure is before the previous leg's actual arrival plus a minimum turnaround, the airline must have **swapped the aircraft** → break. This uses actual times, so it could only clean training/evaluation pairs, never be a model input.
  - **Implausibly short scheduled turnaround** (e.g. under ~20 min) or **two legs of the same tail overlapping in time** → data error → break.
  - **Consistency check (analysis only, never an input):** on valid links, a next leg with `LateAircraftDelay > 0` should usually follow a late previous arrival. Report the share of links that agree; a low share means the chain logic needs fixing.
- Useful features: scheduled ground time (buffer), leg number of the day, first-flight-of-the-day flag, hours since the aircraft's first departure today.
- An aircraft missing for days (maintenance) simply starts a new chain when it returns.
- Note: a missing international round trip (ATL→JFK, [JFK→CDG→JFK missing], JFK→MIA) passes conditions 1 and 2 (same airport, later time); it is caught by **condition 3** because the hidden trip makes the ground time very long. Limitation: a very short missing hop (e.g. a quick cross-border round trip under the threshold) could slip through; this is rare.

---

## 6. Scope

| Item | Choice |
|---|---|
| Airports | 10 hubs: ATL, ORD, DFW, DEN, LAX, JFK, CLT, LAS, PHX, SEA (flights departing from these) |
| Training | **2024 + 2025** (two full seasonal cycles). See "Why 2024 + 2025" below |
| Validation | January–February 2026 |
| Test | March–August 2026 (the last month published by BTS so far) |
| Radar | `n0q`, 1 image/hour, **384×384 crop** (`radar.crop_px` in `config.yaml`; 384 px × 0.005° ≈ 213 km north–south, ≈ 178 km east–west at ATL (longitude degrees shrink with latitude)) per airport, last 3 hourly frames. National images are **not** kept (crop in memory; one debug day kept). Models may downsample crops (e.g. to 128×128) at training time. |
| Data location | **Outside the repo and outside OneDrive**, e.g. `C:\data\flight-delay\`, read from `config.yaml` (`data_dir`) |
| Raw files | BTS, METAR, TAF **kept**. Radar: national images are cut into crops in memory and **never saved** (one debug day kept) |
| Size on disk | About 90 GB in total: 49 GB of raw files (46 GB of 384 px radar crops + BTS/METAR/TAF), 3 GB for Silver and Gold, the rest for caches, models and results |
| Prediction moment | **2 hours before scheduled departure** |
| Graph | Rotation features + GRU (a GNN is a possible extension) |
| ADS-B | Dropped (the 2024 adsb.lol archive alone is ~1,455 GiB; not needed for the core objective) |
| Deployment | Streamlit replay demo, on the PC today; an online version on Hugging Face Spaces is planned |

---

### Why 2024 + 2025 for training
- **Each season is seen twice.** Delays depend strongly on the season (summer thunderstorms, winter snow, holidays). With one year the model sees each month once; with two it learns what is typical, not what happened once.
- **More storm days.** Severe-weather days are rare; the radar and text modalities need many examples of them.
- **The years are similar.** Aeolus statistics: mean departure delay ≈ 12.2 min in 2023 and ≈ 12.6 min in 2024, so recent years behave alike and older data should not confuse the model.
- **Cost is small:** about 90 GB on disk for the whole project (49 GB of raw files), radar download about twice as long (overnight), same code.

### How to do it safely
1. **Download everything from the start** (`period.start: 2024-01-01` is already set in `config.yaml`).
2. **Develop and debug on 2025 only** (filter dates in notebooks; scripts take `--start/--end` where relevant).
3. **Once the pipeline works, include 2024** in the Gold table and in training.
4. **Experiment (Phase 2):** 2025 only vs. 2024–2025, compared on validation. Two years are better by 0.05 min, so both are kept (§23).

### Role of each period (who uses which data)

| Period | Role | Rule |
|---|---|---|
| 2024–2025 | **Training** | Model learns here |
| January–February 2026 | **Validation** | Tuning, early stopping, model choice |
| March–August 2026 | **Final test** | Touched **once** for the final numbers; never used to tune |
| 2026, month by month *(possible extension)* | **Walk-forward replay** (MLOps demo) | Predict month M with a model trained up to M−1, then add M and retrain → every month is still predicted before it is learned from, so results stay honest |
| Months published after the project starts | **Monthly ingestion** *(possible extension)* | Genuinely unseen data; today the scripts are started by hand |
| Today's weather and radar | **Live demo** *(planned)* | No labels needed; flight entered by the user |
| Any day of the test period | **Replay demo** | Predicted vs. actual, side by side |

## 7. Tech stack

Rule: **every tool must solve a real problem in this project.**

### Used
- **Data:** Python 3.12 or later, pandas, **DuckDB** (SQL), Parquet, **pandera** (data checks), `airportsdata`, `python-metar`, `holidays`, Pillow / NumPy (radar crops)
- **Models:** XGBoost, scikit-learn (metrics), PyTorch, torchvision (ResNet18), sentence-transformers (text embeddings), **MLflow** (experiment tracking, local files)
- **Explanations:** SHAP values, computed by XGBoost itself (`src/explain/`): no other package. The text is written by our code. On request, an LLM (`openai/gpt-oss-120b`, through the free tier of the **Groq** API, called with `requests`) words its reasons, and our code checks them
- **API:** FastAPI, run by uvicorn (one flight, `src/api/`), in a **Docker** image
- **Demo and code quality:** Streamlit (replay demo), pytest, ruff, **GitHub Actions** (CI), Mermaid (diagram in the README)

### Planned
- **Online demo:** Hugging Face Spaces, with a pydeck map of an aircraft's chain of flights
- **Optional:** a Databricks test, a few Gold SQL steps for one month (July 2025) run in Spark SQL and compared with the local tables

### Considered and not used
- **Kaggle, Google Colab:** the GPU of the PC was enough
- **PostgreSQL:** the demo reads Parquet files
- **Airflow, Prefect:** overkill for a pipeline started by hand
- **DVC:** the scripts can download the data again
- **Weights & Biases:** same role as MLflow
- **Azure DevOps:** same role as GitHub Actions
- **Azure:** Hugging Face Spaces is simpler for the online demo
- **AWS:** no natural role (the data comes from BTS / IEM)
- **Vercel:** made for websites; Streamlit covers the demo
- **Kubernetes:** far too heavy for one API
- **Evidently:** notebook 04a already compares the inputs between the periods
- **Power BI:** the notebooks and the replay demo already show the results

---

## 8. Repository structure

```
multimodal-flight-delay-propagation/
├── README.md                  # final project presentation
├── pyproject.toml
├── requirements-api.txt       # the 21 packages of the API, pinned: all the Docker image installs
├── requirements.txt           # includes requirements-api.txt, then what the rest of the project adds
├── Dockerfile                 # the API in a container: CPU packages, src/, sql/, and the models of the
│                              #   GitHub Release models-v1, checked with their SHA-256
├── .dockerignore              # excludes everything, then allows only what the Dockerfile copies
├── .env.example               # GROQ_API_KEY and GROQ_MODEL, empty: copied to .env (never in git) to
│                              #   use the LLM
├── config.yaml                # data_dir, airports, date ranges, T_pred offset
│
│   DATA LIVES OUTSIDE THE REPO, at config.data_dir (e.g. C:\data\flight-delay\):
│   ├── raw/                   # Bronze: downloaded files as-is (bts/, metar/, taf/, stations.csv)
│   │   ├── radar_publish_times.parquet  # when IEM wrote every n0q image (stamp_utc, published_utc)
│   │   └── radar_crops/       # one compressed .npz per day: YYYY/MM/YYYYMMDD.npz,
│   │                          #   keys <IATA>_<YYYYMMDDHH> -> 384x384 uint8 palette values
│   ├── silver/                # cleaned, UTC, deduplicated, parsed (built by src.transform.build_silver)
│   │   ├── airports.parquet           # one row per BTS AirportID: codes, tz (airportsdata), station info
│   │   ├── flights/flights_YYYY_MM.parquet   # every BTS row, UTC times, flags, y_ / aux_ columns
│   │   ├── metar/<IATA>.parquet       # one report per (station, time), flags + parsed numbers
│   │   ├── taf/taf_products.parquet   # one kept TAF per (station, issue time)
│   │   ├── taf/taf_groups.parquet     # groups of the kept TAFs: [g_from, g_until) + parsed numbers
│   │   ├── taf/_parts/                # per-station parts (resumable), combined into the 2 files above
│   │   ├── radar/radar_features_YYYY_MM.parquet   # a few numbers per crop key on disk + published_utc of its image
│   │   └── _logs/<table>_<part>.json  # rows in / out, counts, flags, runtime of every build step
│   ├── gold/                  # built by src.transform.build_gold (reads Silver only)
│   │   ├── gold_YYYY_MM.parquet       # one row per HUB DEPARTURE (cancelled / diverted kept,
│   │   │                              #   label_ok = False); prefixes id_ / x_ (inputs only) /
│   │   │                              #   ts_ (when each input became known) / y_ / aux_ +
│   │   │                              #   label_ok / next_label_ok; 165 columns
│   │   └── _logs/gold_YYYY_MM.json    # rows, match rates and reasons, statuses, step runtimes,
│   │                                  #   margins and chain threshold used
│   ├── gold_variants/<NAME>/  # Gold COPIES for checks, same layout as gold/ (months + _logs/):
│   │                          #   build_gold --chain-hours H --gold-dir NAME (H overrides
│   │                          #   chain_break_ground_time_hours for that build only; refused for
│   │                          #   the real gold/ when H differs from config.yaml); read by the
│   │                          #   training command with --gold-dir NAME. chain_24h = the 4 h vs
│   │                          #   24 h check (§23). The real gold/ is never touched by them
│   ├── phase3/                # config phase3_dir (Phase 3; train + validation months only, Phase 4
│   │                          #   adds the test months once with the same frozen encoders):
│   │   ├── units/             #   python -m src.models.units: flight_units.parquet (per label_ok
│   │   │                      #   flight: METAR / TAF / radar unit key of each side, NULL = masked),
│   │   │                      #   metar_units / taf_units / radar_units.parquet (one row per unit:
│   │   │                      #   raw + decoded text, used by train / validation), units_log.json;
│   │   │                      #   python -m src.models.rotation: rotation_legs.parquet (step 3.4:
│   │   │                      #   per label_ok flight, its earlier legs in the current chain, at
│   │   │                      #   most 8, oldest first, values as known at T_pred + their ts_;
│   │   │                      #   one row group per month), rotation_legs_log.json (counts and
│   │   │                      #   the parity with Gold per month), rotation_legs_parts/ (resume)
│   │   └── cache/             #   python -m src.models.embed: text/minilm/<metar|taf>_<raw|decoded|
│   │                          #   raw_stripped>.parquet (text_sha, emb; raw_stripped = raw without
│   │                          #   station id and times), radar/scale.json (dBZ mean / std of
│   │                          #   training units), radar/<resnet18|small_cnn|small_cnn_summer|
│   │                          #   efficientnet_b0|convnext_tiny>/part_YYYY_MM.parquet (unit_key,
│   │                          #   emb), radar/sample/ and
│   │                          #   radar/sample_small_cnn_summer/ (uint8 triples of the small-CNN
│   │                          #   samples), radar/<small_cnn|small_cnn_summer>/encoder.pt +
│   │                          #   train_log.json; emb = float16 bytes
│   │   └── test_months/       #   python -m src.models.test_inputs (Phase 4 part 3): the TEST
│   │                          #   months' units/, cache/ (MiniLM texts, radar encoders of the
│   │                          #   frozen models, frozen radar scale) and rotation legs, same layout
│   │                          #   as above, built once with the frozen encoders; parity.json (the
│   │                          #   part-3 code reproduces the frozen inputs of a validation month),
│   │                          #   test_inputs_log.json (match rates per month, frozen files
│   │                          #   unchanged), _parity/ (the rebuilt validation month)
│   ├── mlruns/                # MLflow tracking (config mlflow_tracking_uri): one run per training
│   │                          #   command, one nested run per model (src.models.train_baselines);
│   │                          #   experiment phase3_unimodal: one run per src.models.train_unimodal;
│   │                          #   experiment phase4_fusion: one run per src.models.fusion;
│   │                          #   experiment phase4_test: one run per frozen model, tagged test
│   ├── results/               # config results_dir: one folder per run (<run_name>/): metrics.json,
│   │                          #   predictions.parquet (evaluation rows), importance.csv, search.csv,
│   │                          #   settings.json, inputs.json (inputs, train-only category levels),
│   │                          #   models/*.ubj (XGBoost; Phase 4 scores the test months with them);
│   │                          #   Phase 3 runs (p3_*): model.pt, settings.json (epochs, curves),
│   │                          #   inputs.json (fitted preprocessing), embeddings_<split>.parquet
│   │                          #   (tabular MLP and rotation GRU: per-flight embedding, kept for
│   │                          #   reference; the fusion retrains both parts end to end);
│   │                          #   Phase 4 runs (p4_<arch>[_<modalities>][_drop_<sources>]
│   │                          #   [_no_dest]_s<seed>_v2; without _v2 = first version, slots-only
│   │                          #   dropout, superseded): metrics.json (+ next-leg scores, gate
│   │                          #   weights), predictions (minutes, chance, next-leg minutes),
│   │                          #   model.pt, settings.json, inputs.json (fitted tabular and
│   │                          #   sequence preprocessing, slots, the inputs a hidden source
│   │                          #   overwrites); <run>_outage_radar/ (the run scored with all radar
│   │                          #   hidden: metrics, predictions); p4_xgb_embeddings/ (XGBoost + 96
│   │                          #   compressed embedding inputs: models/*.ubj, pca.npz, metrics,
│   │                          #   predictions); p4_average_xgb_cross_attention_s2026_v2/ (the
│   │                          #   equal-weight average: predictions, metrics, source hashes);
│   │                          #   phase4_freeze.json (every model the test months will score:
│   │                          #   files + SHA-256, thresholds, the production model); _queue/
│   │                          #   (state + one log per run of python -m src.models.ablation);
│   │                          #   Phase 4 part 3: <run>/test/ (test predictions + metrics at the
│   │                          #   frozen thresholds, written once), phase4_validation_rescore.json
│   │                          #   (every frozen model re-scored on validation by the test scoring
│   │                          #   path), phase4_test_opened.json (the one-time marker, written
│   │                          #   before the first test row was read), phase4_test_window.json
│   │                          #   (rows, unseen levels), phase4_test_flights.parquet (storm day,
│   │                          #   radar gap of every test flight)
│   ├── results/phase5_texts/  # python -m src.explain.text_quality --llm: every answer of Groq
│   │                          #   (llm_reasons_tuning.jsonl, llm_reasons_final.jsonl) and each text
│   │                          #   next to its fact sheet, to be read (.md); 3 older files of the
│   │                          #   first version (llm_tuning, llm_landed, llm_final): 86 flights
│   │                          #   that must not be asked again
│   ├── serving/               # the bundle of the API, written by python -m src.api.bundle (about 200 MB;
│   │                          #   the environment variable AEROGUARD_BUNDLE names another folder): the
│   │                          #   3 XGBoost models, the fusion, ResNet18, MiniLM, the thresholds and
│   │                          #   test results (model.json), the config values the training data was
│   │                          #   built with (rules.json), the airports, the usual METAR minute of
│   │                          #   each station, the radar scale, the example requests; manifest.json =
│   │                          #   SHA-256 of every file, checked at each start of the API
│   ├── aeroguard-models-v1.tar.gz   # serving/ and THIRD_PARTY_LICENSES.txt, packed for the release
│   │                          #   models-v1 (step 5.5)
│   └── THIRD_PARTY_LICENSES.txt     # origin and licence of the files that come from other projects
├── notebooks/
│   ├── 01_explore_bts.ipynb
│   ├── 02_explore_weather_radar.ipynb
│   ├── 03_pilot_join.ipynb
│   ├── 04a_data_quality.ipynb     # reads Silver / Gold only: funnel, season, events, match
│   │                              #   rates, missing values, drift, leakage demos, WN 418 row
│   ├── 04_baseline.ipynb          # reads saved results only: models vs simple rules, alerts and
│   │                              #   cost, calibration, weak spots, importance, settings, summer
│   ├── 04b_training_period_comparison.ipynb   # 1 y vs 2 y: rule from the learning log,
│   │                              #   day-block bootstrap, rule applied
│   ├── 05_unimodal_models.ipynb   # reads saved results only: encoder rule from the learning
│   │                              #   log (stops without it), inputs, each modality alone on
│   │                              #   validation + summer window, encoder differences (day-block
│   │                              #   bootstrap) and the rule applied by code on both windows,
│   │                              #   curves, storm vs clear days, §8 rotation (GRU vs reference,
│   │                              #   0 / 1 / 2+ earlier legs, parity with Gold)
│   ├── 06_fusion_ablation.ipynb   # reads saved results only: fusion rule from the learning log
│   │                              #   (stops without it); §1 which architecture (3 architectures x
│   │                              #   3 seeds, the rule applied by code on seed 2026, seed spread,
│   │                              #   old vs new dropout, radar-outage check, gate weights,
│   │                              #   curves); §2 which modalities matter (every combination,
│   │                              #   sources removed, no destination: seed 2026 + 3-seed spread,
│   │                              #   meaningful differences, storm days); §3 which model goes to
│   │                              #   production (the rule by code, thresholds, the freeze); §4
│   │                              #   the frozen models on the test months (opened once: re-score,
│   │                              #   inputs, every model, production vs XGBoost / fusion,
│   │                              #   modalities in summer, validation vs test, storm days, radar
│   │                              #   gap, calibration and cost)
│   └── 07_error_analysis.ipynb    # reads saved test predictions + Gold test rows only: the three
│                                  #   models (average, XGBoost, fusion) by storm / clear day, radar
│                                  #   gap, hub, month, time of day, buffer, previous leg; where
│                                  #   radar helps; the next leg; the 20 worst flights and their
│                                  #   reasons; what can be foreseen 2 h before departure
├── sql/
│   ├── silver/                # DuckDB SQL, one transformation per file, run by src/transform/silver_*.py:
│   │                          #   airports.sql, flights.sql, metar_flags.sql, metar_dedupe.sql,
│   │                          #   taf_products.sql, taf_groups.sql
│   ├── gold/                  # DuckDB SQL run by src/transform/gold.py, in this order:
│   │                          #   legs.sql (prev / next leg, link rules, chains), departures.sql
│   │                          #   (T_pred, previous-leg status, labels, embargo), chain.sql,
│   │                          #   traffic.sql, network.sql, metar.sql (ASOF), taf.sql,
│   │                          #   radar_frames.sql, radar_summary.sql, storm_days.sql,
│   │                          #   gold.sql (final columns with their prefixes)
│   └── phase3/                # DuckDB SQL run by src/models/units.py: metar_units.sql (the report
│                              #   Gold chose), taf_units.sql (groups in force at the target time);
│                              #   by src/models/rotation.py: rotation_legs.sql (earlier legs of
│                              #   the chain at T_pred, on top of sql/gold/legs.sql: Gold is not
│                              #   rebuilt)
├── src/
│   ├── ingest/                # download_bts.py, build_station_list.py (stations.csv), download_metar.py,
│   │                          #   download_taf.py, download_radar.py, radar_needed_hours.py,
│   │                          #   radar_publish_times.py (archive listings: image publication times),
│   │                          #   utils.py (config, polite HTTP)
│   ├── transform/             # pure functions: to_utc.py, parse_metar.py, parse_taf.py, crop_radar.py
│   │                          # file reading: load.py (the only module that reads data_dir)
│   │                          # Silver: build_silver.py (CLI), silver_io.py (DuckDB/Parquet/logs),
│   │                          #   silver_airports.py, silver_flights.py, silver_metar.py, silver_taf.py,
│   │                          #   silver_radar.py, schemas.py (pandera, Silver + Gold)
│   │                          # Gold: gold.py (pure steps, gold_month), build_gold.py (CLI),
│   │                          #   quality_report.py (writes docs/data_quality_report.md)
│   ├── features/              # rotation.py (link rules, status at T_pred), traffic.py
│   │                          #   (known_late_at), calendar.py (days to holiday); Phase 3:
│   │                          #   weather_text.py (METAR / TAF decoded sentences), radar_image.py
│   │                          #   (palette -> dBZ, 255 mask, cap 75, 128 px, frame order)
│   ├── models/                # Phase 2: data.py (input allowlist FEATURES, locked test split,
│   │                          #   train-only categories), rules.py (constant, naive upstream),
│   │                          #   metrics.py (+ day-block bootstrap), boosting.py (XGBoost tasks,
│   │                          #   search, permutation importance), train_baselines.py (CLI:
│   │                          #   train_and_evaluate, MLflow, results_dir; --gold-dir NAME reads a
│   │                          #   Gold copy), tracking.py, report.py (tables / charts of notebooks
│   │                          #   04 and 04b), chain_check.py (CLI: the 4 h vs 24 h chain check,
│   │                          #   printed + results_dir/chain_check_4h_vs_24h/comparison.json)
│   │                          # Phase 3: tabular.py (NaN encoding, train-only categories and
│   │                          #   scalers), neural.py (one network shape + training loop), units.py
│   │                          #   (CLI: units of every flight), embed.py (CLI: frozen MiniLM /
│   │                          #   ResNet18 / small-CNN caches), radar_cnn.py (CLI: small CNN sample
│   │                          #   + training), train_unimodal.py (CLI: one unimodal model, MLflow
│   │                          #   phase3_unimodal), report_phase3.py (notebook 05), rotation.py
│   │                          #   (CLI: the rotation sequences + parity with Gold + SequencePrep;
│   │                          #   the GRU itself = neural.RotationEncoder)
│   │                          # Phase 4: fusion.py (CLI: one fusion model; FusionSpec = any
│   │                          #   subset of tabular / rotation / text / radar + no_destination +
│   │                          #   drop_sources (a whole source: slots + tabular inputs); late /
│   │                          #   cross_attention / gated; tabular MLP and GRU trained end to end,
│   │                          #   frozen text / radar tables gathered per batch, modality dropout
│   │                          #   of whole sources (slots + tabular inputs at Gold's missing
│   │                          #   values), three heads; --outage-of RUN --hide radar scores a
│   │                          #   saved run with a source hidden; MLflow phase4_fusion),
│   │                          #   ablation.py (CLI: the part-2 runs, one process each, resumable
│   │                          #   queue), xgb_embeddings.py (CLI: XGBoost + PCA-compressed text /
│   │                          #   radar embeddings, training matrix in chunks), production.py
│   │                          #   (CLI: the average, the freeze manifest, verify), report_phase4.py
│   │                          #   (notebook 06: tables, charts, the architecture and production
│   │                          #   rules by code)
│   │                          # Phase 4 parts 3-4 (the ONLY code besides data.py that passes
│   │                          #   allow_test=True): test_inputs.py (CLI: verify the freeze, parity
│   │                          #   on a validation month, the test-month inputs into new files,
│   │                          #   verify again), test_scoring.py (CLI: rescore = every frozen
│   │                          #   model re-scored on validation and compared with its saved
│   │                          #   predictions; score = the one-time marker, then every frozen model
│   │                          #   on the test months at its frozen thresholds), report_errors.py
│   │                          #   (notebook 07: reads the Gold test rows after the marker, never
│   │                          #   writes); report_test.py (notebook 06 §4, saved results only)
│   │                          # Phase 5: demo_data.py (data of the replay demo, saved results only)
│   ├── explain/               # reasons.py (the inputs of XGBoost in 8 groups, their contributions,
│   │                          #   the facts in words; used by the API), global_view.py (CLI: the
│   │                          #   groups over the validation flights, docs/results.md §21),
│   │                          #   briefing.py (our sentences, the fact sheet of the reasons, the
│   │                          #   check), llm.py (the call of the LLM: the only file of the API
│   │                          #   that reaches the internet), text_quality.py (CLI: the measures of
│   │                          #   the texts, docs/results.md §22)
│   └── api/                   # one flight -> its prediction (FastAPI):
│                              #   main.py (endpoints), schemas.py (the request and the answer),
│                              #   tables.py (request -> tables shaped like Silver, with only what was
│                              #   known at T_pred), features.py (-> model inputs, through the
│                              #   functions that built Gold), predictor.py (the two frozen models,
│                              #   their average, the reasons, the text, the answer), bundle.py (CLI: builds and checks the
│                              #   bundle), examples.py (CLI: requests written from real validation
│                              #   flights), check_examples.py (CLI: compares the answers of a running
│                              #   API to these requests, and their first reason, with the known
│                              #   ones, and looks for their text; used by the CI)
├── app/                       # streamlit_app.py (replay demo)
├── tests/                     # pytest tests (see section 10); conftest.py skips the tests marked
│                              #   data when the data folder is not on the machine
├── docs/
│   ├── project_plan.md        # this plan: objective, rules, phases, decisions log
│   ├── learning_log.md        # dated decisions and the decision rules read by the code
│   ├── data_quality_report.md # GENERATED by python -m src.transform.quality_report
│   └── results.md             # model results: validation, the test months once (Phase 4), explanations (Phase 5)
└── .github/workflows/ci.yml   # linter, tests that need no data, trial of the Docker image
```

---

## 9. Golden rules (non-negotiable)

1. **All timestamps in UTC** before any join.
2. **No future information.** Every feature must be known at the prediction moment (scheduled departure − 2 h).
3. **Split by time, never randomly.** Train 2024–2025 → validate early 2026 → test later 2026. (Shown by Aeolus: random splits inflate AUC.)
4. **Fit preprocessing (scalers, encoders, vocabularies) on training data only.**
5. **Every join reports its match rate.** No silent drops.
6. **Every experiment is logged in MLflow** (params, metrics, data version).
7. **The LLM explains; it never predicts.** Every number it writes must match the model output. (Checked by code before its text is shown, section 13.)
8. **Report results honestly**, including where the model fails.
9. **Never commit raw data or secrets** (API keys) to git.

---

## 10. The plan, phase by phase

**Phases, not weeks.** The next phase starts **as soon as** the exit criteria of the current one are met. A ticked box was checked in the code, the notebooks or the tests; an empty box is planned work.

| Phase | Content | Status |
|---|---|---|
| 1 | Understand and connect the data | Done |
| 2 | Pipeline and baseline | Done |
| 3 | One deep model per modality | Done |
| 4 | Fusion and analysis (heart of the project) | Done |
| 5 | Explanations, LLM and demo | Started: the replay demo, the API with its Docker image, the reasons and the text of each prediction, and the CI exist |
| 6 | Finish and present | Planned |

---

### PHASE 1: Understand and connect the data

#### Step 1.1: Setup
**Tasks**
- [x] Create GitHub repo with the structure from section 8; add `.gitignore` for `data/`
- [x] Start `docs/learning_log.md`
- [x] Set up **ruff** (config in `pyproject.toml`)
- [x] Test that each data link in section 4 opens (TranStats works: the fallback copies were not needed)
- [x] Download one BTS month (e.g. July 2025)

#### Step 1.2: Explore flight data (`01_explore_bts.ipynb`)
**Tasks**
- [x] Count flights, airlines, airports
- [x] Plot delay distribution (a long right tail)
- [x] Share of cancelled / diverted flights
- [x] Share of missing tail numbers
- [x] Delays by hour of day, airport, airline
- [x] Share of rows with cause columns filled (exactly the flights that arrived ≥ 15 min late)
- [x] Follow one aircraft (tail number) through a full day and watch delay accumulate

**Verify**
- [x] Row count checked at every run: 631,428 flights, 1 to 31 July 2025
- [x] `DepDel15 == (DepDelay >= 15)` for non-cancelled flights

#### Step 1.3: Weather text (`02_explore_weather_radar.ipynb`)
**Tasks**
- [x] Read one day of METAR for KATL, KJFK and KMIA, and one month of TAF for KATL
- [x] Decode METARs by hand (two reports), then with a parsing library (five)
- [x] Extract: wind speed, gusts, visibility, cloud ceiling, thunderstorm flag, precipitation
- [x] Read one TAF from start to end; understand `FM`, `TEMPO`, `PROB30` and amendments (no `BECMG` at KATL in July 2025)
- [x] **Radar download** (`n0q`, 1 image/hour, 2024 → latest 2026, crops only: test day first, then `radar_needed_hours`, then the full run)

#### Step 1.4: Radar
**Tasks**
- [x] Open one PNG and its `.wld` file
- [x] Convert ATL lat/lon to pixel coordinates using the `.wld` values
- [x] Crop 384×384 around ATL (ATL at pixel (192, 192); identical to the crop stored by `download_radar`)
- [x] Map colours/pixel values to storm intensity (dBZ)
- [x] Display a crop during a known storm next to the matching METAR

**Verify**
- [x] The airport is at the centre of the crop (marked with a cross)
- [x] A known storm day shows strong echoes; a clear day shows almost nothing

#### Step 1.5: Pilot join (`03_pilot_join.ipynb`)
**Tasks**
- [x] Convert BTS local times → UTC with `airportsdata` time zones
- [x] Handle `2400` and overnight arrivals
- [x] For ONE flight (WN 418, ATL → MCI, 1 July 2025): attach previous leg, last METAR before the prediction moment, latest TAF, radar crop
- [x] Check every value against its raw record, and that each of the 11 inputs was known at `T_pred`

**Tests** (`tests/test_time.py`, `tests/test_joins.py`)
- [x] `test_utc_conversion`: ATL 14:30 local on 15 July = 18:30 UTC
- [x] `test_utc_winter`: ATL 14:30 local on 15 January = 19:30 UTC
- [x] `test_2400_handling`: `2400` becomes 00:00 the next day
- [x] `test_overnight_arrival`: an arrival after midnight falls on the next local date (arrival = departure + scheduled duration)
- [x] `test_metar_not_future`: matched METAR time ≤ prediction moment
- [x] `test_taf_not_future`: matched TAF issue time ≤ prediction moment

**Must NOT happen**
- Weather from after the prediction moment attached to a flight
- Local and UTC times mixed in the same join
- A flight matched to another airport's weather

**Phase 1 exit criteria (met):**
- [x] Deliverable done: exploration notebooks + one flight fully joined + passing time tests.
- [x] Tests of this phase pass

---

### PHASE 2: Pipeline and baseline

#### Step 2.1: Medallion pipeline (DuckDB and Python, on one PC)
**Tasks**
- [x] **Bronze:** raw BTS (2024-01 → 2026-08, 32 months), METAR, TAF, radar crops
- [x] **Silver:** UTC times, ICAO codes, cleaned tail numbers, deduplicated METARs (`SPECI` kept), one TAF per station and issue time (amendments kept), cancelled/diverted flagged
- [x] **Gold:** one row per hub departure with all features and the radar crop keys

**Data-quality checks:** define **pandera** schemas for Silver and Gold (types, allowed ranges, non-null keys, UTC timestamps).

**Tests** (`tests/test_gold.py`)
- [x] `test_no_duplicate_flights_and_cancelled_rows_kept`: `flight_key` (date | airline | flight number | Origin | Dest | CRSDepTime) is unique
- [x] `test_all_features_before_prediction_time`: every feature timestamp ≤ prediction moment
- [x] `test_rotation_order`: legs of the same tail are ordered by UTC departure
- [x] `test_ok_crop_keys_exist_in_their_npz`: every referenced crop is in its daily file (July 2025)

**Must NOT happen**
- Silent row loss in joins (always log counts before/after)
- Cancelled/diverted flights used as delay labels

#### Step 2.2: Data quality report (`docs/data_quality_report.md`)
- [x] Rows per step (Bronze → Silver → Gold)
- [x] Match rates: METAR, TAF, radar, previous leg
- [x] Rows removed and why
- [x] Missing-value table per feature

#### Step 2.3: Prediction moment + features
**Prediction moment:** `T_pred = scheduled departure (UTC) − 2 h`

**Features**
- [x] **Previous leg:** if its actual departure ≤ `T_pred`, use its departure delay (and its arrival delay if it has landed); otherwise its status ("late, still on the ground" with the delay already known, or "not due yet") and scheduled info only
- [x] **Planned buffer:** scheduled departure − previous leg's scheduled arrival (valid links only)
- [x] Position of the leg in the aircraft's current chain, largest delay of the chain known at `T_pred`
- [x] Hour, weekday, month, holiday flag, signed distance to the nearest holiday
- [x] Airport traffic: scheduled departures in that hour (and ±1 h), scheduled arrivals at the destination
- [x] Weather numbers from the last METAR and the TAF valid at departure (**origin**)
- [x] Weather numbers from the last METAR and the TAF valid at scheduled arrival (**destination**)
- [x] Radar numbers and crop keys for origin and destination at `T_pred`

**Must NOT happen (leakage traps)**
- Using the previous leg's **final arrival delay** if it lands after `T_pred`
- Using `LateAircraftDelay` / `WeatherDelay` / any cause column **as an input** (they are only known after the flight)
- Using the flight's own `DepTime`, `ArrTime`, `TaxiOut` as inputs

#### Step 2.4: Baselines (`04_baseline.ipynb`)
- [x] Naive baseline: "same delay as known upstream delay at `T_pred`"
- [x] XGBoost on tabular + parsed weather + radar numbers
- [x] Time split: train 2024–2025, validate early 2026, test later 2026
- [x] Experiment: train on 2025 only vs. 2024–2025 (does more history help, or does older data hurt?): two years win by 0.05 min (§23)
  - Same code, **one parameterised function** called twice (no duplicated code)
  - Visible in `notebooks/04b_training_period_comparison.ipynb`: table + bar chart + conclusion
  - Both runs logged in MLflow; result added to `docs/results.md` and the README
- [x] Metrics: MAE (minutes), ROC-AUC, precision, recall, F1 for ≥ 15 min
- [x] Log in MLflow

**Tests**
- [x] `test_split_no_overlap`: max(train date) < min(validation date) < min(test date)

**Phase 2 exit criteria (met):**
- [x] Deliverable done: Gold table + data quality report + baseline results.
- [x] Tests of this phase pass

---

### PHASE 3: One deep model per modality (`05_unimodal_models.ipynb`)

**How it is built (§23):** frozen encoders; each unit (METAR report, TAF groups in force, radar
triple) is embedded once and cached (`python -m src.models.units`, then `python -m
src.models.embed text` / `radar --encoder resnet18`); every model is the same small network
(`src/models/neural.py`) trained by `python -m src.models.train_unimodal --kind ...` on the
GPU, so models differ only by their inputs. **Step 0:** the selection rule of the image and
text encoders is written in `docs/learning_log.md` (heading with "encoder") before any text or
radar model is trained; the code refuses those runs without it. Text and radar runs also run on
the summer window of step 2.4 (train 2024-01 → 2025-05, evaluate 2025-06 → 08), which decides
the weather encoders, with validation as a no-harm check (§23); a run stops if its encoder
learned from a flight of its evaluation window (`small_cnn_summer` = the small CNN of the
summer runs, trained without the summer months).

#### Step 3.1: Tabular encoder
- [x] MLP on the tabular features → embedding + prediction head
  (`p3_tabular_mlp`: the 82 inputs; its per-flight embeddings were saved but never used: the
  fusion trains this part again)
- [x] Compare with XGBoost (deep tabular models often lose to trees — note it honestly):
  `docs/results.md` §13 (MAE 15.13 vs 15.21 min, ROC-AUC 0.8168 vs 0.8174, worse on late flights)
- [x] Missing values need an explicit encoding (XGBoost handles NaN natively, a network does
  not): NaN in the gust and ceiling inputs means "no gust" / "no ceiling", not "unknown" (list
  in `inputs.json` of every run, key `nan_means_none`) → a 0/1 "reported" input next to a
  filled value, never a mean fill; scalers and fill values fitted on training rows only
  (`src/models/tabular.py`; other NaN → a 0/1 "missing" input + the training median)

#### Step 3.2: Text encoder
- [x] Convert METAR/TAF to plain sentences ("gusts 28 knots, heavy thunderstorm, ceiling 1,200 ft"):
  `src/features/weather_text.py` (Silver fields + the weather groups of the text, §23)
- [x] Encode with a small pretrained sentence-embedding model (frozen first):
  all-MiniLM-L6-v2, cache `phase3_dir/cache/text/minilm/`
- [x] Small head → predict delay from text alone (`--kind text`; `docs/results.md` §15)
- [x] Compare: raw coded text vs. decoded sentences vs. parsed numbers (`--kind weather_numbers`):
  raw text first beat the decoded sentence, but most of its lead came from the station id and
  the report times (a no-weather lookup per origin + destination + hour does as well); by the
  rule's addendum (raw text without station id and times vs decoded) **the decoded sentence
  stays** (`docs/results.md` §15)

#### Step 3.3: Image encoder
- [x] Pretrained ResNet18 on the crops (384×384, downsampled to 128×128), frozen
  (frozen ResNet18 cache at 128 px: `python -m src.models.embed radar --encoder resnet18`;
  fine-tuning the last block = optional step, not done)
- [x] Two crops per flight (origin + destination) through a **shared** CNN → two embeddings
  (one encoder for both slots; a side is used only if its 3 frames are "ok", otherwise masked)
- Candidates in this project: small CNN from scratch (trained on a 100,000-flight sample,
  `python -m src.models.radar_cnn sample` / `train`; its summer twin `--variant
  small_cnn_summer`), frozen ResNet18 (default), and, by addendum 2 of the encoder rule, frozen
  EfficientNet-B0 and ConvNeXt-Tiny (torchvision ImageNet weights; `python -m src.models.embed
  radar --encoder efficientnet_b0 convnext_tiny`, one reading pass; EfficientNet-B0 computed in
  float32 because it is unstable in float16 on radar triples, §23). Earthformer-SEVIR = an
  idea, not run
- [x] **Image-encoder comparison** (image-only model, same crops, same split, same epochs, chosen by the encoder rule: **summer window**, validation as a no-harm check, §23):

  | Candidate | Why |
  |---|---|
  | Small CNN from scratch (3–4 conv layers) | Reference: radar maps are not natural photos, ImageNet pretraining may help less |
  | **ResNet18** (pretrained) | Default starting point |
  | EfficientNet-B0 (pretrained) | Similar size, often more accurate |
  | ConvNeXt-Tiny (pretrained) | Modern CNN, heavier |
  | *(Optional)* small ViT | Not run; needs more data |

  - At most 4 candidates
  - Input trick: radar intensity is 1 channel → stack the **last 3 hourly frames as 3 channels** (time-as-channels), which fits pretrained 3-channel models
  - Log each run in MLflow (metrics, params, training time)
  - The **winner** goes into the fusion model; the comparison table goes in `docs/results.md`
  - Result: frozen ResNet18 stays. Small CNN − ResNet18 summer MAE +0.071 [+0.008, +0.132];
    addendum 2: EfficientNet-B0 +0.431 [+0.338, +0.529] (and harm on validation, +0.107),
    ConvNeXt-Tiny +0.069 [+0.010, +0.132] (same ROC-AUC as ResNet18 within luck). No image
    challenger passes (`docs/results.md` §15)
- [x] Stack the last 3 hourly frames (spatio-temporal), for every encoder
- [x] Predict delay from radar alone (`docs/results.md` §15)

#### Step 3.4: Rotation model (only after steps 3.1–3.3)
- [x] Sequence of the aircraft's earlier legs (delay known at `T_pred`, buffer, airports): the
  legs of the current chain (schedule rules, 4 h, never across a broken link), at most the last
  8, oldest first; per leg the status at `T_pred`, departure delay if left by `T_pred`, arrival
  delay if arrived by `T_pred` (NULL + flag otherwise), known minimum delay, scheduled ground
  time before the next leg, scheduled duration, hours between its scheduled departure and
  `T_pred`, origin and destination; same rules as `previous_leg_status_at_t_pred` /
  `known_delay_at`. **`sql/phase3/rotation_legs.sql`, not `sql/gold/`: Gold is not rebuilt**;
  it runs on the output of `sql/gold/legs.sql` itself (`python -m src.models.rotation`, Silver
  flights of M-1, M, M+1, the test months never opened) → `phase3_dir/units/
  rotation_legs.parquet`; pandera schema (every `ts_` <= `T_pred`, values allowed per status,
  ground times of valid links only) + parity with Gold on every flight (newest earlier leg =
  Gold's previous leg: key, status, delays, buffer; length = min(`x_chain_leg_number` − 1, 8))
  + hand-made and data tests (`tests/test_rotation.py`); `docs/results.md` §16
- [x] GRU → embedding → prediction (`--kind rotation`, reference `--kind rotation_numbers`,
  validation only; its per-flight embeddings were saved but never used: the fusion trains this
  part again; `docs/results.md` §16)
- [ ] *(Possible extension)* GNN over rotation graph with PyTorch Geometric

#### Step 3.5: Compare in MLflow

**Verify**
- [x] Each unimodal model is compared with a constant prediction. Every text and radar model beats
  it on the summer window; in winter every model does except the radar-numbers reference, which is
  level with the constant (18.41 vs 18.42 min), not better, and EfficientNet-B0, which is worse
  (18.47); the GRU reaches 15.94 (`docs/results.md` §15–§16). Caveat: text and radar models may
  also recognise the airport (the station id in raw text; fixed ground clutter / terrain patterns
  in radar images), not only the weather
- [x] Training and validation curves look sane (no explosion, no perfect score)

**Must NOT happen**
- Suspiciously perfect scores (almost always leakage; go back to the Phase 2 tests)
- Normalisation statistics computed on validation/test data

**Phase 3 exit criteria (met):**
- [x] Deliverable done: one score per modality, all logged.
- [x] Tests of this phase pass

---

### PHASE 4: Fusion and analysis (`06_fusion_ablation.ipynb`, `07_error_analysis.ipynb`)

**Four parts, in order.** Every choice is made on validation and frozen before the test months
are opened, once (rule written first: `docs/learning_log.md`, heading with "fusion" and "rule";
the fusion code refuses to run without it).

| Part | Content | Data |
|---|---|---|
| 1 | Fusion code (`src/models/fusion.py`); three architectures (late, cross-attention, gated) × seeds 2026 / 2027 / 2028; the architecture part of the rule applied by code (steps 4.1–4.2) | validation |
| 2 | With the chosen architecture (cross-attention), seeds 2026–2028: the 15 modality combinations, the run without destination weather and three whole-source removals (no radar source, no text source, no weather at all) (reported, never used to choose; `python -m src.models.ablation`, a resumable queue); XGBoost with the text and radar embeddings added as compressed features; the equal-weight average of XGBoost and the fusion; the production-model part of the rule (step 4.3 on validation) | validation |
| 3 | Freeze every choice; open the test months once; score every model with the thresholds chosen on validation; the ablation table on the test months (step 4.3). Done 2026-12-01 | test, once |
| 4 | Error analysis (step 4.4, notebook 07; done 2026-12-01); Phase 4 exit criteria | test |

**How the fusion is built (part 1, §23):** the tabular MLP (TabularPrep, the 82 inputs) and the
rotation GRU are trained together with the fusion head, end to end (their saved Phase 3
embeddings are never fused: they were trained on the same flights' labels); text (4 slots:
origin / destination METAR and TAF, decoded sentences, frozen MiniLM) and radar (2 slots,
frozen ResNet18) are frozen embeddings with a small trainable projection; a missing slot is
masked. Embedding tables stay one row per unit, gathered per batch (never a per-flight copy).
Modality dropout in training only: a whole source is hidden with probability 0.15 per flight
(fixed), each on its own draw, as in a real outage: the radar block (the 2 radar slots + every
tabular radar input) and the text block (the 4 text slots + every tabular METAR and TAF input);
hidden inputs take Gold's missing values, encoded by the fitted TabularPrep (§23). Heads: minutes (L1), late ≥ 15 min (BCE), next-leg minutes
(L1 on `next_label_ok` rows only). Any subset of the 4 modalities is one argument
(`--modalities`), plus `--no-destination` (every `x_d_` input and the destination slots)
and `--drop-source radar|text` (a whole source: its slots AND its tabular inputs; leaving
out a modality alone removes the slots only, the parsed numbers stay among the tabular
inputs).

#### Step 4.1: Late fusion (part 1)
- [x] Combine the modality embeddings (concatenation + MLP): `--arch late`, the default of the
  rule (`docs/results.md` §17; replaced by cross-attention under the rule, step 4.2)

#### Step 4.2: Cross-attention fusion (part 1)
- [x] Each modality = token(s); a small transformer/cross-attention block lets them interact:
  `--arch cross_attention` (one token per slot + a learned summary token, 2 transformer layers,
  missing slots masked out of the attention); a third challenger, `--arch gated` (a learned
  weight per modality and flight; average weights saved)
- [x] Multi-task heads: delay minutes, P(≥15 min), next-leg delay
- [x] Architecture chosen by the written rule on seed 2026, seeds 2027 / 2028 reported
  (`docs/results.md` §17, notebook 06 §1): **cross-attention** (with the whole-source dropout;
  narrow: −0.029 min [−0.056, −0.001]); a radar-outage check on validation (`--outage-of RUN
  --hide radar`: all radar hidden on every flight, nothing retrained) shows no loss

#### Step 4.3: Ablation table (parts 2 and 3)
The ablation table (filled in `docs/results.md`: §18 on validation, §19 on the test months) has one
row per model: naive, XGBoost (tabular + parsed weather), then the fusion with all modalities,
without text, without radar, without destination inputs, without rotation, and tabular only. Its
columns: MAE (min), ROC-AUC, Recall@15, Precision@15, Calibration (ECE), Storm-day MAE, Expected cost.

Validation part (part 2, done): every row above plus the other combinations, three
whole-source removals and the production challengers, at seeds 2026–2028, in
`docs/results.md` §18 and notebook 06 §2–§3 (`python -m src.models.ablation`, `python -m
src.models.xgb_embeddings`, `python -m src.models.production average`). By the production part
of the rule, **the equal-weight average of XGBoost and the cross-attention fusion** is the
production model; every model, file and threshold the test will use is frozen in
`results_dir/phase4_freeze.json` (`python -m src.models.production freeze` / `verify`).

Test part (part 3, done on 2026-12-01, opened once): `python -m src.models.test_inputs` (the
freeze verifies; the part-3 code rebuilds the last validation month's inputs identically; the
test-month units, text and radar caches and rotation legs are built with the frozen encoders into
`<phase3_dir>/test_months/`; the freeze verifies again), `python -m src.models.test_scoring
rescore` (every frozen model re-scored on validation by the test scoring code: 81 of 81
bit-identical), `python -m src.models.test_scoring score` (the one-time marker, then all 81
frozen models on the test months at their frozen thresholds). The ablation table, filled for every
model, is in `docs/results.md` §19 and notebook 06 §4: the production average reaches a test MAE
of 17.263 min vs 17.563 for XGBoost (−0.300 [−0.313, −0.288]), ROC-AUC 0.8450 vs 0.8422.

#### Step 4.4: Error analysis (part 4)
Done 2026-12-01 (`notebooks/07_error_analysis.ipynb`, `src/models/report_errors.py`,
`docs/results.md` §20): the production average, XGBoost and the fusion, MAE and ROC-AUC per
group, the average − XGBoost MAE difference with a day-block interval in each group; read-only
(saved test predictions + Gold test rows after the one-time marker; nothing scored or chosen).
- [x] Storm days vs. clear days (+ the April 2026 radar gap)
- [x] Hubs vs. each other (+ months)
- [x] Morning vs. evening (morning / midday / evening, local time)
- [x] Short vs. long buffers (+ no valid previous leg, and the previous leg's status at `T_pred`)
- [x] Worst 20 predictions: look at them one by one and explain why (a reason per flight from the
  data: delay known at `T_pred`, aircraft-swap pattern, event day, BTS cause columns as analysis
  only; + what is foreseeable 2 h ahead for delays over 3 h)
- [x] Where radar helps: storm days, storm-day afternoons, strong echoes at
  `T_pred`, the radar gap; + the next leg by chain position and known delay

**Verify**
- [x] Every number in the table comes from the **test** period (1,181,748 flights, 184 days)
- [x] The same test set is used for every row (every model scored on the same flights, at once)

**Must NOT happen**
- Choosing the best model by looking at the test set (use validation)
- Hiding a result where fusion does not beat XGBoost; analyse it instead

**Phase 4 exit criteria (met):**
- [x] Deliverable done: results table + honest conclusions. **This is the heart of the project.**
  (`docs/results.md` §17–§20, notebooks 06 and 07)
- [x] Tests of this phase pass

---

### PHASE 5: Explanations, LLM and demo

The replay demo, the API with its Docker image, the reasons of each prediction (5.1), their written explanation (5.2) and the CI are built. What is left: the reasons and the text in the replay demo (5.4). The online version and the video (phase 6) come later.

#### Step 5.1: SHAP
- [x] Reasons of one flight, in the answer of the API (`src/explain/reasons.py`): the contributions of XGBoost to the chance of 15+ min late, added up in 8 groups of facts, strongest first
- [x] They explain XGBoost only, half of the average: the answer gives the chances of the two models and warns when they are more than 0.2 apart
- [x] The facts are the values XGBoost read. The decoded weather texts also hold the temperature and the kind of precipitation: never a reason
- [x] Global view on validation: `python -m src.explain.global_view` (`docs/results.md` §21)

**Tests** (`tests/test_reasons.py`, `tests/test_api.py`)
- [x] `test_every_input_is_in_one_group`, `test_every_input_is_behind_one_fact_of_its_group`
- [x] `test_the_groups_and_the_base_add_up_to_the_raw_prediction`, `test_each_contribution_goes_to_its_own_input`
- [x] `test_a_fact_has_one_value_in_the_whole_answer`: the reasons and the facts of the answer read the same row
- [x] `test_the_gust_of_a_temporary_forecast_is_said_apart`
- [x] `test_a_missing_source_is_called_missing_and_nothing_else`
- [x] `test_the_answer_warns_when_the_two_models_are_far_apart`
- [x] `test_the_reasons_of_the_examples` (real data): the main reason of the example "alert" is the aircraft's previous flights

#### Step 5.2: The written explanation (rules in section 13)
- [x] Our code always writes the first sentence (the prediction) and the last one (the next flight)
- [x] A fact sheet of the reasons in plain words (`src/explain/briefing.py`): a writer of their sentences receives nothing else. The decoded weather texts are not in it (section 23)
- [x] Two writers for the reasons: a template in our code, always there, and an LLM on request (`src/explain/llm.py`, Groq)
- [x] One check for both, by our code: a sentence with another number, a number moved to another flight, another direction or an invented word is refused, and the template replaces it
- [x] The measures of the template and of the check on validation flights: `python -m src.explain.text_quality` (`docs/results.md` §22)
- [ ] The measure of the LLM on 60 new flights: the same command with `--llm final`

**Tests** (`tests/test_briefing.py`, `tests/test_llm.py`)
- [x] `test_a_good_and_a_bad_sentence`: one good and one bad sentence for each rule of the check
- [x] `test_a_number_stays_with_its_flight`, `test_a_fact_cannot_be_given_to_the_aircraft`
- [x] `test_the_direction_is_a_locked_word_in_the_right_form`, `test_a_link_with_the_reason_before_must_be_right`
- [x] `test_a_strange_text_is_refused_at_once`: no text can keep the API busy
- [x] `test_every_text_of_the_template_passes_the_check`
- [x] `test_no_fact_is_lost_by_accident`: every fact of `reasons.py` has its plain words, or is left out on purpose
- [x] `test_missing_data_is_not_called_the_weather`, `test_a_storm_at_both_airports_is_told_for_each`
- [x] `test_the_hours_of_our_sentences_are_those_of_the_models`: the 2 and 4 hours are those of `config.yaml`
- [x] `test_our_text_and_a_note_when_the_llm_cannot_be_used`: each way the LLM can fail; the key never comes out
- [x] `test_a_netrc_file_does_not_replace_the_key`, `test_a_wrong_certificate_path_gives_our_text`
- [x] `test_what_is_sent`: the instruction, two invented examples and the reasons, nothing else
- [x] `test_the_guard_starts_before_the_shared_fixtures`: no test can reach the internet
- [x] `test_the_final_numbers_come_from_new_flights`, `test_no_key_in_the_files_of_the_repository`

#### Step 5.3: API (`src/api/main.py`)
- [x] `POST /predict` → delay, chance of 15+ min, risk (low / watch / alert), delay of the aircraft's next flight, what was missing, what was ignored, the reasons (step 5.1) and their text (step 5.2), the main facts used; also `GET /health`, `/model`, `/examples`
- [x] Input validation: a 422 answer that says which fact is wrong (sent before `T_pred`, origin that is not a hub, unknown airport, impossible date, time or delay, METAR of another airport or another time, the same flight twice, wrong image)
- [x] A report or a forecast that cannot be read is passed over, and the answer says so
- [x] One folder with everything the service reads, checked at every start: `python -m src.api.bundle`, then `python -m uvicorn src.api.main:app`
- [x] Written explanation in the answer (step 5.2): the text, who wrote the sentences of the reasons, and a note when the LLM was asked but not used. `POST /predict?llm=true` asks the LLM; without it the service does not call the internet

**Tests** (`tests/test_api.py`)
- [x] `test_api_predict`: returns 200 and the expected fields
- [x] `test_nothing_later_than_t_pred_changes_an_input`: later METAR, TAF, radar images and delays are ignored, and listed in the answer
- [x] `test_a_flight_that_was_due_and_has_not_left_is_late_on_the_ground`: a delay the caller cannot know yet gives the same inputs as BTS after the fact
- [x] `test_a_request_sent_before_t_pred_is_refused`
- [x] `test_a_report_must_carry_its_own_station_and_time`
- [x] `test_an_unreadable_forecast_is_passed_over_and_said`, `test_an_unreadable_report_is_passed_over_and_said`
- [x] `test_earlier_flights_that_are_all_left_out_are_missing_too`
- [x] `test_the_mark_that_ends_a_bulletin_hides_nothing`: `+TSRA=` reads like `+TSRA`
- [x] `test_a_changed_or_missing_file_stops_the_start`, `test_a_file_added_to_the_bundle_stops_the_start`
- [x] `test_validation_flights_match_gold_and_the_saved_predictions` (real data): 26 flights, every status of the previous flight and every missing source; the 79 inputs computed by the service
- [x] `test_the_real_service_works_without_internet` (real data)
- [x] `test_the_text_is_ours_and_nothing_is_sent_without_llm`, `test_the_llm_changes_the_words_and_nothing_else`
- [x] `test_a_slow_llm_does_not_block_the_other_predictions`, `test_an_error_of_the_llm_part_never_breaks_a_prediction`
- [x] `test_a_chance_is_never_certain`: no chance of 0 or 1 in the answer, no "100 %" in the text
- [x] `test_the_texts_of_the_examples` (real data)

#### Step 5.4: Streamlit demo (`app/streamlit_app.py`)
- [x] **Replay mode:** pick a day of the test months → predicted vs. actual
- [ ] **Live mode:** fetch today's METAR/TAF/radar; user types the flight
- [x] Colour-coded flight list + detail view
- [ ] Reasons and written explanation of each prediction (steps 5.1 and 5.2)
- [ ] **pydeck map:** airports + flight legs; the selected aircraft's chain coloured by predicted delay (green → red)

#### Step 5.5: Docker + CI
- [x] `Dockerfile` for the API, from the public repository alone: `docker build -t aeroguard-api .`, then `docker run --rm -p 8000:8000 aeroguard-api`. CPU packages only, a user that is not root, a health check on `/health`
- [x] The models in a GitHub Release (tag `models-v1`), downloaded by the build and checked with their SHA-256
- [x] `.dockerignore` excludes everything, then allows only what the `Dockerfile` copies
- [ ] The app in a container (with the online version, step 6.1)
- [x] `.github/workflows/ci.yml` runs `ruff` + the tests that need no data, at every push to `main` and every pull request
- [x] Second CI job, after the tests: it builds the image, prints its size, starts it without any network, waits until it is healthy, sends the three examples from inside the container and compares the answers, and the first reason of each, with the known ones, and looks for their text (`python -m src.api.check_examples`). First build on 2026-12-29, on Intel/AMD: the three answers within the tolerances, 2.95 GB on disk (`CONTENT SIZE`: 718 MB)
- [x] This job runs on two machines, `ubuntu-latest` (Intel/AMD) and `ubuntu-24.04-arm` (ARM), with the same steps, answers and tolerances: recent Macs build the ARM image, which installs other package files. One machine that fails does not stop the other. Both passed on 2026-12-30, with the same answers within the tolerances
- [x] README badge: CI status

**Tests** (`tests/test_api.py`)
- [x] `test_the_check_of_a_running_api_finds_an_answer_too_far`, `test_every_example_has_a_known_answer`
- [x] `test_the_real_service_works_without_internet` (real data) also compares the three answers with the known ones

**To publish other models:** build the bundle again, then pack it in `data_dir`, with a new number: `python -m tarfile -c aeroguard-models-v2.tar.gz serving THIRD_PARTY_LICENSES.txt`. The new release gets its own tag; its address and SHA-256 go into the `Dockerfile`, the new answers into `src/api/check_examples.py`. The file of a release is never replaced: every older version of the `Dockerfile` needs it.

**Phase 5 exit criteria:**
- [ ] Deliverable done: working demo + passing CI.
- [ ] Tests of this phase pass

---

### PHASE 6: Finish and present

#### Step 6.1: Deploy
- [ ] Online version of the demo (Hugging Face Spaces)
- [ ] *(Optional)* Databricks test: a few Gold SQL steps for one month (July 2025) run in Spark SQL and compared with the local tables
- [ ] *(Possible extension)* monthly replay: feed 2026 month by month, retrain, champion vs. challenger, plot performance

#### Step 6.2: Documentation
- [x] `README.md`: problem, architecture diagram (Mermaid), data sources, how to run, results table, limitations (a final version follows the online demo)
- [ ] `docs/cloud_architecture.md`: short note (1 page + diagram) on how the system would run in production in the cloud — scheduled ingestion, Delta tables, model registry, containerised API, monitoring, monthly retraining
- [ ] Record a 2-minute **demo video** (OBS / Loom) and add a GIF of the map to the README

---

## 11. Data tricks checklist

**Time**
- [x] Everything in UTC; summer/winter time handled
- [x] `2400` and overnight flights handled
- [x] Features only from before `T_pred` (one exception, the tail number: BTS gives the aircraft that really flew, §5)
- [x] Previous-leg info limited to what is known at `T_pred`

**Joins**
- [x] Last METAR at or before `T_pred` (never after)
- [x] Latest TAF issued at or before `T_pred`, valid at departure (origin) or at the scheduled arrival (destination)
- [x] Match rates measured and reported
- [x] Missing tail numbers, duplicates, cancellations handled
- [x] `SPECI` (special) METARs kept; true duplicates removed

**Model training**
- [x] Time split, never random
- [x] Preprocessing fitted on training data only
- [x] Extreme delays handled: absolute error, so the model predicts the median (no log transform, no capping of the delay)
- [x] Class imbalance handled: alert thresholds chosen on validation, and the right metrics (not plain accuracy); no class weights
- [x] Cause columns never used as inputs

**Honesty**
- [x] Each modality's contribution measured (ablation)
- [x] Failures reported

---

## 12. Evaluation protocol

| Item | Choice |
|---|---|
| Split | Train 2024–2025 · Validate early 2026 · Test later 2026 |
| Regression metric | MAE (minutes); also report on storm days |
| Classification metrics (≥ 15 min) | ROC-AUC, precision, recall, F1, calibration curve |
| Propagation metric | MAE on next-leg delay |
| **Cost-style metric** | Expected operational cost of the model's alerts: missed delays × cost of an unanticipated delay + false alarms × cost of an unnecessary action. Cost values live in `config.yaml` (`cost_missed_delay`, `cost_false_alarm`) and are **stated assumptions with a cited source or a sensitivity analysis** — never presented as real airline figures |
| Baselines | Naive upstream delay; XGBoost |
| Model selection | On validation only |
| Ablation | Remove one modality at a time (section 10, Phase 4) |
| Error analysis | Storm/clear, hub, time of day, buffer length, worst 20 cases |

> Accuracy alone is misleading: most flights are on time, so a model that always says "on time" looks accurate. Always report precision and recall.

---

## 13. LLM layer rules

Built in step 5.2: `src/explain/briefing.py` (our sentences, the fact sheet, the check) and `src/explain/llm.py` (the call of the LLM).

**Role:** put the reasons of a prediction into short, clear English. **Never** let the LLM make the prediction, or decide what is shown.

**Who writes what.** Our code always writes the first sentence (the prediction) and the last one (the next flight). In between, each reason gets one sentence. A template in our code writes it by default: it always works, without key and without internet. When the caller asks (`POST /predict?llm=true`), an LLM words the same facts. The same check, written in our code, reads both: the sentences of the LLM each time, before they are shown, and ours in the tests and the measures. No reason, no key, limit reached, no answer in time, sentence refused, any error: the answer gives our text and a note that says why. There is no second try.

**What a writer receives: the reasons, nothing else.** No flight number and no predicted number. This is the fact sheet of the example "calm":
```json
{
  "reason 1": {"what": "its [aircraft]", "effect": "[lowers] the chance", "facts": [
    "its [previous flight] has already [landed], [33 min early], after it [left 3 min early]"]},
  "reason 2": {"link": "also", "what": "the [delays already known at ATL]", "effect": "[lower] the chance", "facts": [
    "with [4 % of the 84 departures planned in the last 2 hours already 15 or more minutes late]"]}
}
```

**Our two sentences**
- The first one starts with "Seen 2 hours before departure": a request can be sent later, when the flight has already left. The delay is a median, called "typical"; next to an alert, a small one is introduced by "even with"
- The last one starts with "If its aircraft leaves LAX again within 4 hours": 37 % of the validation flights have no such next flight
- A chance is never 0 % or 100 %: after rounding it stays between 0.0001 and 0.9999, in the answer too

**Rules of the sheet**
- The words in brackets are locked: they hold the name of the reason, its direction and the meaning of a fact (which flight, what happened, how much, early or late). A writer copies them and chooses the words around them
- Our code chooses the form of the verb: always "raises" or "lowers" for reason 1 ("the main reason is ..., which raises"), then "raise" or "lower" after a plural name. It also gives the link with the reason before: "also" or "on the other hand"
- Signed minutes are words: "33 min early", "54 min late", "on time"
- The reasons are among the 3 strongest, each at least a fifth of the strongest. The text has 4 sentences at most, so two reasons fit next to the next flight: the strongest one, then the strongest of the other side when they go both ways. Two facts at most for each
- A fact that a traveller would not understand is left out (age or kind of a report, station maintenance, dBZ). An invalid link to the previous flight is "no previous flight that connects to this one (after a night stop, for example)", told for one reason only. A storm at both airports is told for each
- When the facts told are only missing sources, the reason is "the missing weather data for ORD", never "the weather at ORD"
- No decoded weather text: it holds the temperature and the kind of precipitation, which XGBoost never read

**Rules of a sentence, checked by our code**
- One sentence for each reason, of 400 characters at most. It names the reason, and the first one says "main reason"
- A fact is told with all its locked words, in their order, or not at all. Between two of them, only the words of this fact and a few links ("which", "that", "after it" ...) may stand. The word "flight" is not used more often than in the facts told. This refuses "..., and this flight left 45 min late" and "..., and so is this flight". "Aircraft" stands only in the name of the reason or where a fact has it
- Outside the locked words there is no number, in digits or in letters
- The direction is told with its locked word, no other verb. Only the first reason may leave it out, when it goes the way of the risk ("the main reason is ..." for an alert that it raises)
- "Also" is refused for a reason that goes the other way than the one before, and "but", "however", "on the other hand" for one that goes the same way
- Any other word must be one of the facts told, or in a short list of ordinary words. This refuses an invented cause, another airport, a negation or a promise ("will") without having to list them
- When the two models disagree, our code adds a fixed sentence at the end

**What the check cannot see:** clumsy English, or a wrong link made of ordinary words only ("because of this" between two reasons). The measures are in `docs/results.md` §22.

**The text encoder of Phase 3 uses no LLM:** METAR/TAF are decoded into sentences by fixed rules, then embedded (MiniLM).

---

## 14. MLOps

| Piece | Today | Planned, or possible extension |
|---|---|---|
| Tracking | MLflow for every run | Model registry with versions |
| Tests | pytest for time, joins, leakage, models, the API and its texts; pandera schemas for Silver and Gold; the Docker image tried with the real models | Test of the app |
| CI | GitHub Actions runs the linter and the tests that need no data, then builds and tries the Docker image of the API | Small training smoke test |
| Packaging | Docker image of the API; its models come from a GitHub Release and are checked at the build and at each start | Image of the app; image published in a registry |
| Deployment | The replay demo and the API run on the PC | Hugging Face Spaces (planned) |
| Data refresh | Download scripts, resumable, started by hand | Daily METAR/TAF/radar ingestion; monthly BTS retraining, champion vs. challenger, replayed over 2026 |

> Honest limit: BTS labels arrive monthly with a lag, so retraining can only be monthly, not daily.

---

## 16. Risks and fallbacks

| Risk | Sign | Fallback |
|---|---|---|
| TranStats unreachable | Download fails during setup | Copies on Kaggle (section 4); not needed |
| Pipeline too slow | Phase 2 much longer than planned | Cut to 5 airports |
| Radar download too slow | Not finished when Phase 3 starts | Fewer hours (e.g. every 2 h) or fewer months |
| Radar adds nothing | Ablation shows ~0 gain | Report it honestly; focus on storm-day analysis and rotation |
| Fusion worse than XGBoost | Phase 4 table | Analyse why; keep XGBoost as production model, fusion as research result |
| GPU memory limits (6 GB) | Out-of-memory errors | Smaller crops (128 px), frozen encoders |
| LLM hallucination | A number, a word or a direction that is not in the fact sheet | Refused by our check: the text of the template is shown (built, section 13) |
| The LLM is stopped or its free limits change | Note in the answer of the API | The template is the default; `GROQ_MODEL` names another model |
| Time pressure | Behind schedule | Drop Could → Should items, never Must items |

---

## 17. Priorities: Must / Should / Could

**Must**
- [x] Clean joined Gold dataset
- [x] XGBoost baseline
- [x] Multimodal fusion model + ablation table
- [x] LLM explanation (in the API; the demo comes next)
- [x] Demo: replay
- [ ] Demo: live
- [x] README

**Should**
- [x] Cross-attention fusion
- [x] Destination weather + radar
- [x] Cost-style metric
- [ ] Cloud architecture note
- [ ] Demo video
- [x] SHAP (reasons in the answer of the API)
- [x] GitHub Actions CI
- [x] API
- [x] Docker for the API

**Could**
- [ ] GNN on rotations
- [ ] Monthly retraining replay
- [ ] Databricks test on one month (section 7)

---

## 19. Glossary

| Term | Meaning |
|---|---|
| **ATC** | Air Traffic Control (not used in this objective; the previous objective) |
| **BTS** | US Bureau of Transportation Statistics |
| **Tail number** | The aircraft's registration, e.g. N123DL |
| **Rotation** | The chain of flights one aircraft flies in a day |
| **Turnaround / buffer** | Time on the ground between two legs |
| **Propagation** | A delay passing from one flight to the next |
| **METAR** | Routine airport weather observation (coded text) |
| **TAF** | Airport weather forecast (coded text) |
| **SPECI** | Special METAR issued when weather changes fast |
| **dBZ** | Radar reflectivity; higher = stronger precipitation/storm |
| **UTC** | Universal time used for all joins |
| **`T_pred`** | Prediction moment = scheduled departure − 2 h |
| **Leakage** | Using information not available at prediction time |
| **Ablation** | Removing one part to measure its contribution |
| **Medallion** | Bronze (raw) → Silver (clean) → Gold (ready for ML) |
| **MAE** | Mean absolute error, in minutes |
| **ROC-AUC** | How well the model ranks delayed vs. on-time flights |

---

## 21. Coding rules for this repository

1. Follow the **Golden rules** (section 9) in all code; no shortcut that breaks them.
2. Convert every timestamp to **UTC** before any join; use `airportsdata` time zones.
3. Never use BTS cause columns (`LateAircraftDelay`, `WeatherDelay`, `NASDelay`, `CarrierDelay`, `SecurityDelay`) or the flight's own actual times (`DepTime`, `ArrTime`, `TaxiOut`, `WheelsOff`, ...) as model inputs.
4. All features must be timestamped ≤ `T_pred` (scheduled departure − 2 h).
5. Use **time-based splits only** (train 2024–2025, validate early 2026, test later 2026).
6. Log every training run to **MLflow**.
7. Every join function must log row counts before/after and the match rate.
8. Write **pytest** tests for each new transformation (time, joins, leakage, API).
9. Keep raw data out of git; **never write data inside the repo**. Read `data_dir` and all paths from `config.yaml`.
10. Respect IEM rate limits (≤ 1 request/second, station by station).
11. Prefer small, readable functions with docstrings; explain non-obvious code in comments.
12. Every script takes parameters (dates, airports) so the same code runs on a small sample and on the full scope.
13. Apply the broken-chain rule (section 5) when building rotations.

---

## 22. Related work and our contribution

### Closest existing work
| Work | What it does | What it lacks (vs. this project) |
|---|---|---|
| **Aeolus** (Xu et al., NeurIPS 2025 Datasets & Benchmarks) — https://arxiv.org/abs/2510.26616 · https://github.com/Flnny/Delay-data | BTS 2016–2024 + Meteostat hourly weather; three modalities: tabular, flight chains, flight network graph; temporal splits; tabular, sequence and graph baselines | No radar images; no METAR/TAF text; chains grouped by airline + flight number + date (not tail number); no explicit operational prediction moment |
| **Padova student project** — https://github.com/kevinbrugnera/Flight-Delay-Forecasting | Tabular + flight-chain LSTM+MLP fusion on Aeolus | Same gaps as above |
| Many GitHub BTS + METAR projects | Classic ML (Random Forest, LightGBM, XGBoost) on tabular + parsed weather | Not multimodal deep learning; usually no propagation modelling |

### Useful findings
- Aeolus reports modest AUC for tabular models (< 0.63) due to class imbalance.
- Aeolus shows random splits inflate AUC by ~0.057 on average vs. temporal splits: supports Golden rule 3.

### Our contribution
> Aeolus (NeurIPS 2025) introduced tabular, flight-chain and graph modalities for delay prediction, using hourly weather numbers and chains built from flight numbers. This project adds two perceptual modalities — radar imagery (CNN) and METAR/TAF weather text (language-model embeddings) — builds rotations from real aircraft tail numbers, enforces a strict operational prediction moment (only observations and forecasts already published 2 hours before departure), and measures each modality's contribution through ablation. Each prediction comes with its reasons and a text checked by code. An online version is planned.

---

## 23. Decisions log

| Date | Decision | Reason |
|---|---|---|
| 2026-10 | Objective changed from ATC readback/hearback error detection to multimodal delay propagation | No public labelled readback/hearback error data; delay data is open, large and linkable |
| 2026-10 | Axis: Operational Efficiency (operational disruption risk) | The team project had no objective for operational efficiency yet |
| 2026-10 | US domestic flights only (BTS) | Only open flight-level delay data with tail numbers |
| 2026-10 | Scope: 10 hubs, train 2025, test 2026 (**supersedes** an early suggestion of calendar year 2024 with 20–30 airports, which was chosen only because ADS-B overlapped then) | Feasible in 6 weeks; tested on recent data; ADS-B dropped so 2024 is no longer needed |
| 2026-10 | `T_pred` = scheduled departure − 2 h | Realistic operational lead time; forces leakage-safe features |
| 2026-10 | ADS-B dropped | Very large, optional, not needed for the core objective |
| 2026-10 | Data stored outside repo/OneDrive; raw files kept | 120 GB storage budget; reproducibility; avoid cloud sync |
| 2026-10 | Tools: Python, DuckDB/Databricks Free Edition, MLflow, PyTorch, FastAPI, Streamlit, Docker, GitHub Actions, Azure for Students (**superseded**: see the 2026-12 row "Databricks, Kaggle and Colab not used"; section 7 has the current list) | Free |
| 2026-10 | Tool policy: core = Databricks, MLflow, pandera, Streamlit + pydeck, Hugging Face Spaces, GitHub Actions, ruff; extras = Power BI, Evidently, Azure, Codecov, demo video; skip Vercel, AWS, Kubernetes (**superseded**: see the 2026-12 row "Databricks, Kaggle and Colab not used"; section 7 has the current list) | Every tool must solve a real problem |
| 2026-10 | Inputs include destination weather and radar; tabular encoder explicit; cost-style metric; cloud note as deliverable | Arrival conditions affect delays |
| 2026-10 | Download scripts in `src/ingest/` (BTS, station list, METAR, TAF, radar), resumable, config-driven | Reproducible Bronze layer; same code for sample and full scope |
| 2026-10 | Training period extended to **2024 + 2025** | Two full seasonal cycles: every month (and storm season) seen twice, more rare severe-weather days; pipeline built on 2025 first to limit risk; 1-year vs 2-year comparison reported as an experiment |
| 2026-10 | 2026 data = validation + final test; walk-forward replay and monthly ingestion use it without leakage | Clear separation between learning, tuning and evaluation |
| 2026-10 | Image encoder chosen by a small validation comparison (scratch CNN, ResNet18, EfficientNet-B0, ConvNeXt-Tiny, optional ViT) | Evidence-based choice; radar ≠ natural images |
| 2026-10 | Plan organised in **phases** with exit criteria instead of fixed weeks | Move on as soon as a phase is done; finishing early is allowed |
| 2026-10 | Storage 120 GB → radar `n0q` kept with crop-and-delete; crops stored compactly | High quality without filling the disk |
| 2026-10 | Deep training on Kaggle GPU; Databricks for joins/Delta/MLflow; DuckDB as local fallback (**superseded**: see the 2026-12 row "Databricks, Kaggle and Colab not used") | Databricks Free Edition has no GPU and daily quotas |
| 2026-10 | PostgreSQL not needed (Could): the demo reads precomputed predictions from Parquet/DuckDB | Less setup; focus on the model |
| 2026-10 | No separate "sample phase": exploration uses one month; code is parameterised by dates and run on everything once correct | Saves time under the 6-week deadline |
| 2026-10 | Rotation chains built per tail over continuous UTC time; a ground time above the data-chosen threshold (`chain_break_ground_time_hours`, set in Phase 1 step 1.2) starts a new chain | Overnight rest/maintenance absorbs delays; red-eyes cross midnight |
| 2026-10 | Chain break threshold chosen from the ground-time distribution; overnight stops and maintenance handled as chain breaks | Delay propagation mostly happens within an operating day |
| 2026-10 | PC Parquet = master copy; develop joins in DuckDB; run the real Bronze/Silver/Gold pipeline + MLflow on Databricks; export Gold back (**superseded**: see the 2026-12 row "Databricks, Kaggle and Colab not used") | No data split, quota-proof |
| 2026-10 | Renamed airports handled by `airport_aliases` in `config.yaml` (first case: `DJT` → `PBI`; used by `build_station_list` and `radar_needed_hours`); Silver keys airports on BTS `OriginAirportID` / `DestAirportID`; IEM weather ids that differ from the code go in `weather_station_ids` (PBI: METAR `DJT`, TAF `KPBI` + `KDJT` as two raw files, merged in Silver) | One physical airport = one station and one category for the model; BTS codes can change mid-period (PBI → DJT, Aug 2026), and IEM handles the rename differently for METAR (history moved) and TAF (archive split) |
| 2026-11 | Radar crop size **256 → 384 px** (≈ 213 km N–S, ≈ 178 km E–W at ATL); old 256 px crops deleted, never mixed (`download_radar` checks the size of existing `.npz` files) | A storm moving 40–50 km/h covers ~100 km in the 2 h between `T_pred` and departure; 256 px saw only ~±70 km. Same download time (same national images); storage ~34 GB of crops instead of ~15 GB |
| 2026-10 | Repo private at start, public after cleanup (end of Phase 1–2) | Clean first impression; unlimited Actions minutes on public repos |
| 2026-11 | `chain_break_ground_time_hours` = 4 | July 2025 (training data): histogram valley at 4.0–4.5 h; extra risk after a late arrival drops from +11 points (3–4 h) to +4 (4–5 h) and ~0 at 6–12 h (+4.2 points again at 12–24 h, 21,711 links); to recheck on all months and with a 4 h vs 24 h check in Phase 2 |
| 2026-11 | Silver built as **DuckDB SQL for set-based work** (`sql/silver/`, one transformation per file) + **Python for text parsing and radar pixels**, reusing the tested `src/transform` functions; where SQL re-implements one (TAF product tie rule, TAF group periods) a parity test compares both | Fast, and meant to be portable to Spark SQL (not tested); one tested definition of every rule; each step can be read on its own |
| 2026-11 | `silver/airports.parquet`: a time zone for **every** BTS AirportID (airportsdata, alias-aware: DJT → PBI), while weather and radar stay limited to the 314 `stations.csv` airports (`has_weather_station`) | With zones from stations.csv only, July 2025 had 4,250 `no_time_zone` departures (49 small airports, previous legs of hub flights) |
| 2026-11 | `flight_key` = FlightDate \| airline \| flight number \| Origin \| **Dest** \| **CRSDepTime** (unique on every month); a missing part stays empty; flight number stored as nullable `Int64` | The old key (date, airline, number, origin) has 2 duplicate rows (2026-01-04 F9 3237 JFK → CVG and JFK → LAS, both cancelled). One flown row has no flight number (2024-08-25 F9 MIA → ATL, N343FR): kept, key `2024-08-25\|F9\|\|MIA\|ATL\|0600`; without `Int64` that month's keys would read `1080.0` |
| 2026-11 | Silver `tail` = `Tail_Number` stripped and upper-cased, empty → missing (`tail_raw` kept) | 2 flown rows have lower-case letters (N360Fr, n346FR): same aircraft as the upper-case spelling |
| 2026-11 | In Silver, labels are prefixed `y_` (`y_DepDelay`, `y_DepDel15`) and analysis-only columns `aux_` (ArrDelay, ArrDel15, DepTime, ArrTime, TaxiOut, WheelsOff, the 5 cause columns, CancellationCode) | Known only after the flight: the prefix makes an accidental model input visible (Golden rule 2) |
| 2026-11 | Flight time flags: `sched_inconsistent` has **three states** (`ok` / `inconsistent` / `not_checkable`); summary `time_quality` with precedence invalid > no_time_zone > dst_ambiguous / dst_nonexistent > invalid_duration > sched_inconsistent > sched_not_checkable > ok | "False" must never mean "not checked"; one column says the most serious problem of a row. `sched_not_checkable` (CRSArrTime not a valid clock text while departure and duration are fine) added so that `ok` always means "checked" |
| 2026-11 | METAR dedupe, one row per (station, time), in this order: drop a short `AUTO … MADISHF` copy when a full report shares the time → else keep the `COR` → else the longest text → else the first row; each dropped row counted with its reason. `maintenance` = a separate `$` token anywhere (military stations write `$ COR 2257`) | DuckDB's ASOF join picks an arbitrary row when times tie, so the choice must be made in Silver |
| 2026-11 | TAF: one product per (station, issue time), **highest `product_id`** wins (same rule as `latest_taf_at_or_before`); `kind` from the `product_id` suffix, never from `is_amendment`; TEMPO/PROB periods whose end is before their start (IEM misreads end hour "24" on day 30/31) **rebuilt from the raw `DDHH/DDHH` text** (`rebuild_group_end`, flag `period_rebuilt`); groups starting ≥ issue + 24 h flagged `beyond_horizon` | `is_amendment` is empty for part of the file; 86/86 KATL broken periods (89.5 % thunderstorm groups) rebuilt exactly; 30 h TAFs exist and the 24 h horizon keeps the safe side |
| 2026-11 | Radar Silver features: shares ≥ 20/40/50 dBZ over pixels ≠ 255, `max_dbz` / `max_dbz_near` (41 × 41 px ≈ ±11 km) **capped at 75**, **−35 = no echo**, **NaN = no image** (no pixel inside the composite) | Clear sky is information, a missing image is not; isolated artefact pixels reach 92 dBZ |
| 2026-11 | A TAF product is identified by **(station, product_id)**, not product_id alone; Silver checks (station, issued) and (station, product_id) are unique over all stations | One NWS bulletin can carry the TAFs of several airports under one product_id (2 real cases: TTN 2025-11-24 `…TAFABE`, SAT 2026-05-12 `…TAFAUS-AAA`, each with its own forecast groups) |
| 2026-11 | Gold column prefixes: `id_` identifiers, `x_` model inputs **only**, `ts_` the moment each time-dependent input became known, `y_` labels, `aux_` analysis only; plus the two label filters `label_ok` / `next_label_ok`. `gold.input_columns()` = the `x_` columns | The model's allowlist is one rule; the schema checks every column has a prefix and every `ts_` ≤ `T_pred` − margin (Golden rule 2 testable row by row) |
| 2026-11 | Gold keeps every hub departure, **cancelled and diverted ones included**, with `label_ok = False` (also False without `T_pred`: 7 `dst_ambiguous` hub departures) | The data-quality report can count them; they still exist for the traffic counts of other flights; never a delay label (this plan, Phase 2) |
| 2026-11 | Traffic counts (origin departures in the hour / ±1 h, destination arrivals in the arrival hour) count **every scheduled row, cancelled flights included** | Counting only flown flights would leak future cancellations (a quiet hour = many cancellations) |
| 2026-11 | Network-state feature: among flights scheduled to leave the origin in [`T_pred` − 2 h, `T_pred`), the share **already known** to be ≥ 15 min late at `T_pred` (left late, or not left and ≥ 15 min past schedule; a cancelled flight = not left) | Strong signal of airport-wide disruption; a flight leaving after `T_pred` never counts by its real delay (`known_late_at`, parity- and leakage-tested) |
| 2026-11 | **Model inputs never use another flight's `Cancelled` / `Diverted` flags.** Previous-leg link for inputs = schedule rules only (`link_rules_at_t_pred`: airport, ground time too long / short / unknown); status = `previous_leg_status_at_t_pred` (a cancelled leg = "not left yet": late on the ground / not due; a diverted leg is never "arrived"). Chains use the same schedule rules. `link_rules` (all rules) stays for the propagation label and `aux_prev_*_full` | BTS does not say when a flight was cancelled; a diversion happens during the previous flight. July 2025: 415 previous legs divert after `T_pred`, 30 are cancelled after their own departure (itself after `T_pred`): "broken link" would tell the model the future. 979 July flights (0.48 %) change; the reference numbers (75.15 %…) are reproduced with the full rules |
| 2026-11 | Holiday as a **signed distance** to the nearest major US holiday (New Year, Memorial Day, Independence Day, Labor Day, Thanksgiving, Christmas; real date, not the observed day off), clipped to ±7, + `x_is_holiday` | 2025: Thanksgiving Day was the calmest day (9.1 % late), the Saturday–Tuesday after 33.6 / 48.7 / 38.0 / 32.4 %: a 0/1 flag mixes opposites |
| 2026-11 | Propagation label: `next_label_ok` = valid link to the next leg (`link_rules`) + next leg flown and not diverted + **split embargo** (a training row whose next leg is in validation, and validation → test, loses its label); `y_next_*` are NULL when `next_label_ok` is False | The label must not come from the next period; NULL so the embargo cannot be undone by accident |
| 2026-11 | Event days **kept and flagged** (`aux_event_day`, config `event_days`): it_outage_2024 (2024-07-19 → 23), shutdown_faa_cuts_2025 (2025-11-07 → 14), winter_storm_2026_01 (2026-01-24 → 27, validation); causes checked in the news, sources in the report | Real disruption the model meets in production; cancelled flights are not labels, so those days are a biased sample: reported, not hidden |
| 2026-11 | METAR in Gold = the last **readable** report (`parse_ok`) with valid ≤ cutoff, at most 24 h old (`too_old` otherwise); IEM backfill copies kept with `aux_*_metar_backfill`; `aux_*_metar_skipped_failed` counts a newer unreadable report | A failed report would blank every METAR number; a report > 24 h old describes another day (HDN / WYS outages) |
| 2026-11 | TAF inputs: base group at the target time + over all groups in force: any TS, TS only in TEMPO/PROB, max probability among groups with TS (base 100, PROB 30/40, TEMPO has none → 0 if only TEMPO), min visibility, min ceiling, max gust; NULL + `x_*_taf_covered = False` when not covered | TEMPO has no written probability: no number invented; NULL in a TEMPO / PROB group means "as in the base group", so min / max ignore it |
| 2026-11 | Radar inputs: newest frame (share ≥ 20 / ≥ 40 dBZ, max dBZ near the airport), trend = newest − oldest share ≥ 40, number of frames with an image; the 3 crop keys kept (`id_*_crop_key_lag*`) for the Phase 3 CNN, each frame's status in `aux_` | Simple numbers for XGBoost; a missing newest frame stays missing (never an older or future frame silently) |
| 2026-11 | Availability margins **metar 10 / taf 5 / radar 0** minutes (`config.yaml` `availability_margin_minutes`), plus a **per-frame radar publication check**: a frame is used only if its national image was written on IEM at or before `T_pred` − margin (`raw/radar_publish_times.parquet`; otherwise status `published after T_pred`, counted like a missing frame), and `ts_*_radar` = the publication time of the newest frame used. **Rule: margin = p95 of the measured delay, rounded up to 5 min** | **METAR**, measured live on 2026-11-24 (aviationweather.gov API, `receiptTime − obsTime`, 3,200 reports of 313 of our airports over ~24 h): median 3.6 min, p90 5.3, p95 6.2, p99 10.9; 98.4 % within 10 min (rare outliers 50–58 min) → 10 min. Cost on July 2025 (202,956 flown hub departures): the METAR changes for 23.7 % of flights, median origin METAR age at `T_pred` 27 → 39 min. **TAF**, measured the same way (`dbPopTime − issueTime`, latest TAF of 310 airports): median 0.4 min, p95 1.1, 99.7 % within 5 min → 5 min. Cost on all 6,188,382 hub departures: the TAF changes for 3.6 % (origin) / 2.8 % (destination), median origin TAF age 72 → 77 min. **Radar 0**, measured: IEM writes each n0q composite about 1.5 min BEFORE its stamp (HTTP `Last-Modified` on 5 days incl. both 2025 DST days; live on 2026-11-24: image 10:25 online at 10:23:34; the listings of all 976 days: 99.85 % of the hourly images before their stamp). The mosaic uses radar products from the 15 min before the run, so the content is older than the stamp. The 34 late hourly images (up to 24 h late) are removed per frame by their publication time; a margin would not catch them (margin 60 still leaves 0.2 % of flights) and would make the newest frame one hour older for ~19 % of flights. **Limitation:** METAR / TAF arrival times exist only for the last ~15 days (METAR) and ~30 days (TAF); IEM's "entered" time is the issue time again. So 2024–2025 METAR / TAF delays cannot be measured: the margins assume today's delays. Radar is the only source checked over the whole period |
| 2026-11 | METAR reports whose text contains the word **FIBI** ("filed but impracticable to transmit") are **never model inputs**: the Gold METAR join skips them exactly like an unreadable report (the previous readable non-FIBI report, same 24 h limit); `aux_*_metar_skipped_fibi` and the Gold log count the skipped ones | A FIBI report was not sent on time, so its real arrival time is unknown: it may not have existed at `T_pred` (Golden rule 2). Silver: 13,002 readable FIBI reports (7,462 normal + 5,540 IEM backfill copies, 2023-12-30 → 2025-10-17). Before the fix Gold used one for 1,208 origin / 1,943 destination flights (3,025 flown flights, all train); after: 0. Cost: 17 train destination METARs become `too_old` |
| 2026-11 | **Aircraft-swap details are analysis only.** `x_prev_break_reason` becomes `aux_prev_break_reason_sched` (same values, same rules); `x_buffer_min` = the scheduled ground time **only on a link valid for inputs** (`x_has_prev`), NULL on every broken link; new `aux_buffer_min_sched` = the scheduled ground time of every same-airport link (the former `x_buffer_min`). `x_prev_status` still says `broken link`; the labels, `next_label_ok`, `aux_prev_*_full` and the chain rules are unchanged. Gold: 84 `x_`, 46 `aux_`, 165 columns | BTS `Tail_Number` is the aircraft that really flew, not the one planned at `T_pred`. A planned rotation never puts one aircraft on two overlapping legs, so an overlap or an airport mismatch mostly exists because the airline swapped aircraft (or a leg is missing from BTS), and BTS does not say when the swap was decided: it may be after `T_pred` (same reasoning as the Cancelled / Diverted decision above). Train `label_ok` rows (4,563,583): valid link with the previous leg in the air 2,944,504 (64.5 %), 18.9 % late (≥ 15 min), median delay −2 min; `ground_too_long` 844,802 (18.5 %), 17.0 %, −3; `ground_too_short` 129,128 (2.8 %), 90.6 %, +66; `airport_mismatch` 106,267 (2.3 %), 41.8 %, +5 (mean +65); scheduled buffer < 0 (overlap, inside `ground_too_short`) 85,782, 95.6 %, +85. A reviewer check (XGBoost, 400,000 training rows, scored on validation): ROC-AUC 0.817 with the details vs 0.805 without; on the flights without a swap pattern 0.793 vs 0.792: the details add almost nothing on normal flights, nearly all their gain comes from the swap rows (61 % late in validation) |
| 2026-11 | **Test split locked until Phase 4.** `src/models/data.py`: `load_split("test")` and any read of a test month raise `TestSetLocked` unless `allow_test=True`; nothing in Phase 2 passes it (a test scans `src/` and notebooks 04*); the training command refuses a training or evaluation window that touches the test months. Phase 4 scores every model once, at the same time, with the thresholds chosen on validation (the XGBoost models are saved in `results_dir/<run>/models/` for that) | One look at the test months turns them into a second validation set: no honest final number would be left. Model selection, early stopping and thresholds on validation only (Golden rule 3) |
| 2026-11 | **XGBoost minutes model = `reg:absoluteerror`** (late >= 15 min: `binary:logistic`; next leg: absolute error too) | MAE is the plan's minutes metric; the absolute error predicts the median, so the long tail (p99 209 min, max 3,360 min in training) does not drag every prediction up. Consequence: 83 % of the validation predictions are within 10 min of 0 (56.8 % of the flights leave early); the chance model flags the risky flights. Validation: MAE 15.21 min vs 18.42 (constant) / 19.57 (naive upstream) |
| 2026-11 | **Thresholds chosen on validation, two kinds:** precision / recall / F1 at the threshold with the best F1 (XGBoost: chance >= 0.301, precision 57.5 %, recall 59.2 %); the cost-style metric at the CHEAPEST threshold for the stated costs (`cost_missed_delay` 1 / `cost_false_alarm` 0.2, stated assumptions: chance >= 0.167, 95.6 per 1,000 flights vs 213.8 without alerts), with a sensitivity table (false alarm 0.1 / 0.2 / 0.5 / 1.0, each with its own cheapest threshold). Phase 4 uses the same thresholds unchanged | A threshold chosen on the test would be a test-set choice. The best-F1 threshold ignores costs: at a false-alarm cost of 0.1 it would cost 96.6 per 1,000 flights, more than "alert every flight" (78.6), while the cheapest threshold costs 66.0 |
| 2026-11 | **1 year vs 2 years: day-block bootstrap rule**, written in `docs/learning_log.md` on 2026-11-26 before any result: 2024 + 2025 is kept only if the 95 % interval of MAE(2 y) − MAE(1 y) on validation is entirely below 0 (59 days resampled with replacement 1,000 times, seed 2026); otherwise 2025 only. Notebook 04b prints the rule from the log (stops without it) and applies it by code. **Result: −0.051 min, interval [−0.067, −0.033] → training keeps 2024 + 2025** (ROC-AUC +0.0017, [+0.0008, +0.0027]); same function, inputs, settings and validation days | Choosing the rule after the result would allow picking whatever looks best. Days, not flights, are resampled: flights of one day share the weather and the airport state. The gain is small (0.3 % of the MAE); the interval is narrow because both models score the same flights |
| 2026-11 | **MLflow and results under `data_dir`:** `mlflow_tracking_uri` file:///C:/data/flight-delay/mlruns (MLflow 3.17 keeps the file store only behind `MLFLOW_ALLOW_FILE_STORE=true`, set by `src/models/tracking.py`), `results_dir` C:/data/flight-delay/results. One MLflow run per training command (parameters, Gold version = rows per split + SHA-256 of the Gold files, feature list, metrics, training time, peak memory) with a nested run per model; `results_dir/<run>/` holds metrics.json, predictions.parquet, importance.csv, search.csv, settings.json, inputs.json, models/. Notebooks 04 / 04b only read these files | Golden rule 9 (no data in the repo); notebooks that never retrain run in seconds; a metric added later is recomputed from the saved predictions (`--refresh-metrics`) without retraining; `mlflow migrate-filestore` can move the runs to a database later |
| 2026-11 | **Constant inputs dropped:** an input with one single value in the training rows of a run is removed and logged: `x_o_metar_ok`, `x_o_taf_covered` (always True in all 24 training months: every hub always has a usable METAR and TAF) → 82 inputs | A constant carries no information; computed per run on its own training rows (2025 alone and the summer backtest drop the same two) |
| 2026-11 | **x_dest (about 300 destinations) chosen per model on validation** among plain native category / regularised (`max_cat_threshold` 16, `min_child_weight` 50) / removed, at depth 8 and 10: 6 settings on a fixed 25 % training sample (1,140,896 rows, seed 2026), early stopping on validation, the chosen setting retrained on all 4,563,583 rows. **Chance model C8 (x_dest removed)**: ROC-AUC 0.8140 vs 0.8137 regularised / 0.8113 plain; **minutes model B10 (regularised, depth 10)**: MAE 15.322 vs 15.333 removed / 15.373 plain (depth 8). The next-leg model uses B10. Importance = permutation on validation | Plain `x_dest` is the worst setting at both depths for both models: the trees memorise airports (overfitting). Gain importance ranks inputs very differently from permutation (`x_crs_elapsed_min` #10 vs #35, `x_prev_status` #7 vs #2), so it is not used to judge inputs |
| 2026-11 | **Summer backtest = diagnostic only:** train 2024-01 → 2025-05, evaluate 2025-06 → 2025-08 (inside the training period), with and without the weather inputs (`x_o_` / `x_d_`), number of trees from the main run, no threshold; never used to choose a model, no test row | Validation is winter (origin TAF thunderstorm in 0.3–0.4 % of its rows vs 5–9 % in summer): it cannot show what weather inputs are worth. Result: ROC-AUC 0.8405 → 0.8468 with weather (+0.006), +0.012 on thunderstorm days (MAE 27.88 → 27.19 min), +0.003 on the other days |
| 2026-11 | **Chain threshold check 4 h vs 24 h (the check promised in the 4 h row): 24 h wins by the rule, the switch is NOT applied yet.** A Gold copy built with 24 h (`build_gold --chain-hours 24 --gold-dir chain_24h` → `data_dir/gold_variants/chain_24h/`; the real Gold and `config.yaml` stay at 4 h) has the same rows and `label_ok` in every month and split and the same validation flight keys; the training run `main_chain_24h` reuses the settings of `main_2024_2025` (B10 / C8, same 82 inputs, early stopping on validation). Validation, same 333,366 flights: MAE 15.21 → 15.01 min, **difference −0.197, 95 % day-block interval [−0.232, −0.158]**; ROC-AUC 0.8174 → 0.8256 (+0.0082 [+0.0073, +0.0091], reported). Morning flights (before 09:00 local): ROC-AUC 0.698 → 0.732. Next leg on the 211,134 flights labelled in both Golds: MAE 16.30 → 16.25. Inputs: valid previous link 76.3 % → 92.9 % of train `label_ok` rows, previous leg "arrived" 6.3 % → 22.4 %, mean chain length 3.05 → 28.0 legs. **Rule result: 24 h replaces 4 h.** Switching = `chain_break_ground_time_hours: 24`, real Gold rebuilt (`--force`), step 2.4 retrained and notebooks 04 / 04b re-run: a separate decision → see the next row | Rule written in `docs/learning_log.md` before the run (2026-11-27): 24 h only if the MAE(24 h) − MAE(4 h) interval is entirely below 0; the interval is. The gain comes from overnight links: the previous evening's leg (arrived, with its known delay) and the overnight buffer become inputs; the 4 h valley in the ground-time histogram separated turnarounds from overnight stops, but an overnight stop still carries information. To weigh before switching: BTS `Tail_Number` is the aircraft that really flew, and a swap during a long stop at the same airport is invisible in the schedule; 24 h accepts many more 4–24 h stops as valid links (same limitation as the aircraft-swap row, larger exposure). Notebook 01's chain numbers and the quality report describe 4 h |
| 2026-11 | **Chain threshold stays 4 h; the switch to 24 h is not made** (decided 2026-11-27, after the check of the previous row). `config.yaml` keeps `chain_break_ground_time_hours: 4`; the real Gold, step 2.4 and notebooks 04 / 04b stay as they are; the Gold copy `data_dir/gold_variants/chain_24h/` is no longer needed | Validation, same saved predictions, four groups by the previous-leg link (swap pattern = real-Gold `aux_prev_break_reason_sched` `ground_too_short` / `airport_mismatch`; the others from `x_has_prev` in both Golds): **swap pattern** 20,727 flights, 61.1 % late, mean predicted chance 41.5 → 54.5 %, MAE 61.19 → 57.97 min; **stop of 4–24 h** (broken with 4 h, valid with 24 h) 59,024, 15.5 % late, chance 20.5 → 14.9 %, MAE 14.76 → 13.90; **valid in both** 245,696, 19.3 % late, MAE 11.21 → 11.30; **broken in both** 7,919, 26.8 % late, chance 28.9 → 40.7 %, MAE 22.27 → 26.00. With 4 h the overnight-stop flights share `broken link` with the swap flights and are overrated (20.5 % predicted vs 15.5 % real); 24 h moves them out, which helps them, but leaves `broken link` as a swap flag (train: 57 % late with 24 h vs 28 % with 4 h): it leaks the aircraft swap (aircraft-swap row above). So the swap flights gain and the flights still broken are overrated (40.7 % vs 26.8 %). All non-swap flights together (312,639): +0.003 min, 95 % day-block interval [−0.020, +0.024]. On the flights without the swap leak, the rule written beforehand gives 4 h. This matches notebook 01, "Does a late arrival still make the next leg late?": after a late arrival, the extra chance that the next leg leaves late is +11.6 points at 3–4 h, +4.1 at 4–5 h and about 0 at 6–12 h (+4.2 points again at 12–24 h, 21,711 links) |
| 2026-11 | **Phase 3 runs on the GPU with frozen encoders and a per-unit embedding cache.** torch 2.14.1+cu130 replaces the CPU build in the venv (tested first in a throwaway venv; Smart App Control did not block it). Downloads: torchvision ResNet18 ImageNet weights (download.pytorch.org, 46.8 MB) and sentence-transformers/all-MiniLM-L6-v2 (Hugging Face, 91.6 MB in the cache). Each unit (METAR report, TAF groups in force, radar triple) is embedded once, cached as Parquet under `phase3_dir`, and the models train a small head on the cached numbers | Measured on this PC: ResNet18 at 128 px 268 images/s on the CPU vs 5,741 on the GPU (fp16); MiniLM 267 texts/s on the CPU vs about 6,000 on the GPU (fp16). Units of train + validation: 1.78 M radar triples, 1.95 M METAR reports, 1.17 M TAF texts: hours on the CPU, minutes on the GPU. A frozen encoder is never fitted on our labels, so the cache holds no label information and Phase 4 adds the test units with the same encoders |
| 2026-11 | **Decoded METAR / TAF sentence = the Silver parsed fields + two things read from the coded text: the present-weather groups** (light snow, freezing rain, fog ...) **and the METAR temperature** (`src/features/weather_text.py`, deterministic, no language model). A NaN gust is left out (no gust), a NaN ceiling is written "no ceiling"; in a TEMPO / PROB group a NaN is left out (as in the base group). Remarks (except the thunderstorm hint) and pressure are not decoded: the raw text keeps them | The Silver fields keep one `precip` flag and no temperature, while validation is winter. Validation METAR reports: 5.4 % have snow, ice pellets or a freezing phenomenon, 55 % of those with a precipitation word (train 21 %); 28.9 % are at or below 0 °C (train 7.6 %), and no Gold input carries temperature. Without them the decoded sentence would only restate the parsed numbers in words, and "raw vs decoded" would compare information, not form |
| 2026-11 | **Neural-network inputs (`src/models/tabular.py`), fitted on training rows only:** gust / ceiling NaN → a 0/1 `__reported` input + a fill (gust 0, ceiling = the highest training ceiling); every other nullable input of the Gold spec → a 0/1 `__missing` input + the training median; numbers clipped to their training 0.1–99.9 % range, then standardised; categories as embeddings: code 0 = unseen (a zero vector, never trained), 1 = missing, 2.. = training levels | §10 step 3.1. The flags follow the Gold column spec, not the data, so a NaN that first appears in validation still gets its flag. Clipping keeps a 1,000-minute delay from setting the scale. An unseen destination means "nothing known", like XGBoost's NaN |
| 2026-11 | **Radar image unit = (airport, lag2, lag1, lag0) as 3 channels**, used for a flight only if all three frames are "ok" (otherwise that radar is masked). dBZ = value × 0.5 − 32.5 for 0..254 (0 = no echo → −32.5, just below the weakest echo), 255 → masked, cap 75 dBZ; 384 → 128 px by 3 × 3 block means over the unmasked pixels; one mean / standard deviation measured on 3,000 random training units (seed 2026); masked pixels = the training mean | Clear sky stays information and "outside the image" stays missing (§4), with no special value for "no echo". Silver has 0 crops with a 255 pixel: the mask is a safety net (masked pixels are counted in the cache log) |
| 2026-11 | **One network shape and one training rule for every Phase 3 model** (`src/models/neural.py`): MLP 512 → 256 → a 128-number embedding → minutes head (L1) + late head (binary cross-entropy); loss = L1 / training MAE of the median + BCE; AdamW, learning rate 1e-3, batch 4,096, learning rate / 3 when the validation loss stops improving, early stopping after 3 epochs without improvement, the best epoch's weights kept (one checkpoint, so one embedding per flight for Phase 4). A missing text / radar slot is masked (zeros + a 0 flag), never an empty text or a blank image | The models then differ only by their inputs, so the comparison measures modalities, not tuning. L1 predicts the median like XGBoost's `reg:absoluteerror`, so the MAE is comparable. Tabular MLP vs XGBoost on validation: MAE 15.13 vs 15.21 min (−0.081, day-block interval [−0.117, −0.044]), ROC-AUC 0.8168 vs 0.8174 (−0.0007 [−0.0017, +0.0003], within luck); MAE on the late flights 52.1 vs 50.7 (the MLP stays closer to 0) |
| 2026-11 | **Encoder selection rule first, enforced by code:** `train_unimodal` (text, radar and their numbers references) and `radar_cnn train` stop with `RuleMissing` until `docs/learning_log.md` has an entry whose heading contains "encoder"; notebook 05 prints the rule and stops without it. Every text / radar run also reports the summer window of step 2.4 (train 2024-01 → 2025-05, evaluate 2025-06 → 08), which then became the deciding window (row "Phase 3 encoder choice" below) | Same reasoning as the 1 y vs 2 y rule: a rule chosen after the results could pick whatever looks best. Validation is winter (thunderstorms rare), so the summer window shows what the weather inputs are worth |
| 2026-11 | **Small CNN from scratch trained on a fixed sample** (100,000 training + 20,000 validation flights with at least one usable radar side, seed 2026; four stride-2 convolutions → 128 numbers, one CNN for origin and destination), then frozen and treated exactly like ResNet18: every unit embedded, the same head trained on all flights | Both image candidates are then compared on the same flights with the same head. Training the CNN on every flight would need every triple at 128 px on disk (1.78 M × 49 KB ≈ 87 GB) |
| 2026-11 | **The summer runs use their own small CNN, trained without the summer months.** `small_cnn_summer` (`python -m src.models.radar_cnn sample / train --variant small_cnn_summer`): same size and seed as `small_cnn` (100,000 training flights + the same 20,000 validation flights), training flights drawn from 2024-01 → 2025-05 only, trained for exactly the best number of epochs of `small_cnn` (the validation flights are only reported), its own embedding cache; used only by the summer runs (refused on validation). **Every text / radar run checks that its encoder never learned from a flight of its evaluation window** (`radar_cnn.check_encoder_window`, `EncoderLeak` otherwise; saved in `metrics.json` → `encoder_check`). ResNet18 and MiniLM learned from no flight | `small_cnn` drew its 100,000 training flights from all of 2024–2025: 13,168 of them (13.2 %) are in June–August 2025, the summer evaluation window. Its summer score would come partly from flights it learned from, and a frozen encoder cannot be undone by the head. The number of epochs comes from `small_cnn` (chosen on validation), so nothing is chosen on the summer window |
| 2026-11 | **Phase 3 encoder choice: the summer window decides, validation is a no-harm check** (rule written in `docs/learning_log.md` on 2026-11-29, before any text or radar result). Image: frozen ResNet18 is the default; the small CNN replaces it only if the 95 % day-block interval of MAE(small CNN) − MAE(ResNet18) on the summer window (train 2024-01 → 2025-05, evaluate 2025-06 → 08) is entirely below 0 AND the same difference on validation is not entirely above 0. Text: the decoded sentence is the default; raw text replaces it under the same two conditions. Text vs parsed numbers and radar images vs radar numbers are reported, not used to decide (whether text and radar add anything on top of the tabular inputs is measured in Phase 4). Notebook 05 applies the written rule by code on both windows (`report_phase3.apply_encoder_rule`). The step 2.4 row "summer backtest = diagnostic only" stays for step 2.4 | Validation is January–February: an origin TAF thunderstorm in 0.3–0.4 % of its rows. The test months are March–August, with summer storms. A choice made on validation alone would pick the weather encoders in the season where weather matters least. The summer runs are trained only on months before the window and reuse the number of epochs chosen on validation; validation still blocks a candidate that is clearly worse in winter. **Result (2026-11-30):** image: small CNN − ResNet18 summer +0.071 min [+0.008, +0.132] → **ResNet18 stays**. Text, first result: raw − decoded summer −0.199 [−0.273, −0.113], validation −0.079 [−0.124, −0.028] → raw would replace decoded; but raw text starts with the station id and the report times, and a lookup with no weather (training late rate per origin + destination + local hour, smoothed with 50 pseudo-flights) reaches the same validation scores (MAE 18.18 / ROC-AUC 0.617 vs raw 18.20 / 0.618). **Addendum** written before its check (learning log, 2026-11-30): raw text without station id and day / time groups ("raw stripped") vs decoded, same conditions. Raw stripped − decoded summer −0.035 [−0.094, +0.025], validation −0.019 [−0.053, +0.017] → **the decoded sentence stays** and is the text form of the fusion; raw − raw stripped −0.164 [−0.217, −0.102] (summer): about 80 % of raw's lead was where and when. The first raw-vs-decoded result stays reported. **Addendum 2** (written before the runs): frozen EfficientNet-B0 and ConvNeXt-Tiny (torchvision ImageNet weights, same 128 px triples, scale, head and settings; EfficientNet-B0 computed in float32 because in float16 it drifts 18 % from float32 on radar triples, lowest cosine 0.43) each against ResNet18, same rule; several passing → lowest summer MAE. EfficientNet-B0 − ResNet18 summer +0.431 [+0.338, +0.529], validation +0.107 [+0.043, +0.170]; ConvNeXt-Tiny summer +0.069 [+0.010, +0.132], validation +0.017 [−0.020, +0.055] → **none passes, ResNet18 stays** (image encoder of the fusion) |
| 2026-11 | **Rotation sequence (step 3.4) built from Gold's own chains, without rebuilding Gold.** `sql/phase3/rotation_legs.sql` (run by `python -m src.models.rotation`) reads the output of `sql/gold/legs.sql` itself (same schedule rules, `link_rules_at_t_pred`, and the 4 h threshold of the real Gold; Silver flights of M-1, M, M+1 with Gold's row order; test-month files never opened) and writes `phase3_dir/units/rotation_legs.parquet`: per label_ok flight, the earlier legs of its current chain, at most the last 8, oldest first, never across a broken link (no break reason, no buffer of a broken link: aircraft-swap row above). Per leg only what is known at `T_pred` (status, departure / arrival delay if already known, else NULL + flag, known minimum delay, ground time before the next leg, scheduled duration, hours before `T_pred`, airports), each known value with its `ts_` <= `T_pred` (pandera). Models: `--kind rotation` = a GRU (64 hidden, airports as training-only embeddings) whose last state is one masked slot of the common head, per-flight embedding saved for Phase 4; `--kind rotation_numbers` = Gold's rotation `x_` through the same MLP (reference). Validation only (rotation is not weather) | One definition of the chain rules (legs.sql) and a check on every flight that the sequences say exactly what Gold says: the newest earlier leg is Gold's previous leg (key, status, delays, buffer) and the length is min(`x_chain_leg_number` − 1, 8): 0 mismatches over 4,896,949 flights, 0 values known after `T_pred`. Rebuilding Gold for an input only the GRU uses would change the Gold version logged by every Phase 2–3 run. 8 legs keep nearly everything (more than 8 for 0.86 % of training flights; 0 earlier legs 23.7 %, 1 26.1 %, 2+ 50.1 %). Result (validation): GRU MAE 15.94 / ROC-AUC 0.7534 vs reference 16.22 / 0.7459, GRU − reference −0.286 min [−0.312, −0.261] (reported, not a decision); 0 on flights without an earlier leg, −0.101 [−0.123, −0.076] with one, −0.561 [−0.613, −0.509] with 2 or more. The tabular MLP (15.13) stays better: whether the sequence adds next to the tabular inputs is the Phase 4 ablation |
| 2026-11 | **Phase 4 fusion design (part 1): one network trained end to end on the tabular and rotation parts, frozen weather encoders, rule first.** `src/models/fusion.py`: the tabular MLP (TabularPrep, the 82 inputs) and the rotation GRU are trained together with the fusion head; their saved Phase 3 per-flight embeddings are never fused. Text = 4 slots (origin / destination METAR and TAF, decoded sentences, frozen MiniLM), radar = 2 slots (origin / destination, frozen ResNet18), each with a small trainable projection; a missing slot is masked (zero vector + flag). Three architectures: late fusion (default of the rule), cross-attention (one token per slot + a learned summary token, 2 transformer layers, missing slots masked out of the attention) and gated (a learned weight per modality and flight, softmax over the modalities present). Modality dropout in training only: the text block and the radar block are each hidden with probability 0.15 per flight (fixed, not tuned). Three heads: minutes (L1), late ≥ 15 min (BCE), next-leg minutes (L1 on `next_label_ok` rows only); early stopping on the sum of the three validation parts. Any subset of the 4 modalities is one argument, plus `--no-destination` (every `x_d_` input and the destination slots). Experiment `phase4_fusion`; the code stops until `docs/learning_log.md` has the fusion rule (written before any fusion run) | A head trained on the Phase 3 per-flight embeddings of the training flights would learn from inputs made by networks that already saw those flights' labels (stacking leakage: the inputs look better on training rows than they will on new rows); training end to end avoids it. Text and radar hold no label and their encoders were chosen in Phase 3 by the encoder rule, so they stay frozen and cached. Modality dropout: the test months have missing radar (the April 2026 gap: 5,265 flights with a missing origin frame) while training almost never does (origin radar masked for 0.2 % of training flights); a fixed probability chooses nothing on validation. Limitation (fixed by the whole-source dropout, row below): the dropout hid the radar slots, not the radar numbers among the tabular inputs, which are also missing during the gap. Memory: the embedding tables stay one row per unit on the GPU (2.4 GB) and each flight keeps only 6 row numbers; a per-flight copy of the 6 slots would take about 25 GB. The Arrow join and the month-by-month sequences give arrays identical to the Phase 3 code (checked on train 2025-12 + validation) |
| 2026-11 | **Fusion architecture: late fusion stays** (superseded by the whole-source dropout row below: with that dropout the rule picks cross-attention) (architecture part of the fusion rule, applied by code in notebook 06 §1 on seed 2026). Cross-attention − late fusion MAE −0.005 min, 95 % day-block interval [−0.024, +0.012]; gated − late fusion −0.007 [−0.027, +0.014]: neither interval is entirely below 0. Late fusion seed 2026: validation MAE 15.077, ROC-AUC 0.8175, next-leg MAE 16.148. Parts 2–4 use late fusion | Rule written in `docs/learning_log.md` before any fusion run. Reported, not part of the rule: at seeds 2027 and 2028 the challengers are also slightly lower (−0.013 to −0.030 min), every interval containing 0; averaged over the seeds they are 0.013–0.016 min below late fusion (under one second per flight), about the size of the seed-to-seed MAE spread (0.007 late, 0.018 cross-attention, 0.008 gated). Cross-attention takes 14–22 min of training per run vs 2.5–4.7 min. Gated weights: tabular 0.47–0.55, rotation 0.48–0.51 when present, text 0.03–0.07, radar 0.06–0.09. Same seed run twice gives slightly different numbers (MAE 15.083 vs 15.077): GPU training is not bit-reproducible |
| 2026-11 | **Modality dropout hides a whole SOURCE, as in a real outage** (training only, probability 0.15 per flight, each block on its own draw, both sides at once): the radar block = the 2 radar slots + every tabular radar input (`x_o_radar_*`, `x_d_radar_*`); the text block = the 4 text slots + every tabular METAR and TAF input (`x_o_metar_*`, `x_d_metar_*`, `x_o_taf_*`, `x_d_taf_*`). A hidden input takes exactly the value Gold writes for a missing source (radar: `n_frames` 0 and every other radar number NULL; METAR: `metar_ok` False and every other METAR column NULL; TAF: `taf_covered` False and every other TAF column NULL, the kind included), encoded by the run's fitted TabularPrep (missing flags 1, training fills). Nothing is hidden at prediction time. The 9 part-1 runs were re-run (`p4_<arch>_s<seed>_v2`); the first ones are kept and tagged `superseded`. **Result: by the architecture rule, cross-attention replaces late fusion** (seed 2026: −0.029 min, 95 % day-block interval [−0.056, −0.001]; gated −0.008 [−0.029, +0.012]); parts 2–4 use cross-attention | A real outage removes the whole source: during the April 2026 radar gap (test months) the radar images AND every radar number are missing, and a METAR / TAF outage blanks both the text and the parsed numbers. Hiding only the slots taught the model a case that never happens (no image but radar numbers present), while the real case (radar numbers missing) appeared for about 0.2 % of training flights. Gold's missing values were read on the label_ok rows of the training and validation months (radar missing: 121,903 destination + 1,068 origin rows; METAR: 1,762; TAF: 22,336; origin METAR / TAF never missing), and the validation flights whose destination radar (9,217), METAR (114) or TAF (1,466) is really missing carry exactly the encoded values the dropout writes. Outage check on validation (all radar hidden on every flight, nothing retrained): the chosen cross-attention model goes from MAE 15.049 to 15.037 and ROC-AUC 0.8182 to 0.8179; the same architecture with the slots-only dropout loses 0.109 min and 0.0059. The whole-source dropout also lowered the MAE of every architecture a little (0.012–0.019 min, mean of 3 seeds). The decision is narrow: the gain (0.029 min) is smaller than late fusion's seed spread (0.033 min) and does not pass at seeds 2027 / 2028 (reported only); cross-attention trains in 14–23 min per run vs about 5 for late fusion |
| 2026-11 | **Phase 4 part 2 runs: every modality combination, the run without destination weather and three whole-source removals, cross-attention, seeds 2026–2028, reported only.** `python -m src.models.ablation` runs one fusion at a time, each in its own process, seed 2026 for every configuration first (the plan's ablation rows first), then 2027, then 2028; a run whose `metrics.json` exists is skipped (resumable; a `STOP` file pauses it between two runs). New option `--drop-source radar\|text` (`FusionSpec.drop_sources`): a removed source loses its slots AND its tabular inputs (radar: the 10 `x_*_radar_*` inputs; text: the 48 METAR and TAF inputs), while leaving out the text or radar modality removes the slots only. The 3 all-modality runs of part 1 are reused: 54 new runs. A difference to the full fusion is called meaningful only if its 95 % day-block interval excludes 0 AND it is larger than the seed spread = the larger of the two models' MAE ranges over the three seeds | The rule says the combinations are reported, never used to choose, and that a difference counts only beyond the luck of the days and of the training run; it does not define the seed spread of a difference, so the larger of the two ranges is used (the stricter of the simple choices). "Without radar" in the plan's table can mean no radar images or no radar at all: both are measured. One process per run starts with a clean memory (peak 3.0–8.1 GB per run, about 9 GB free). Result (validation, `docs/results.md` §18): 54 runs in 13.9 h, none failed. Tabular + rotation (15.033 min, mean of 3 seeds) is level with all modalities (15.046); meaningful: without rotation +0.127, tabular only +0.111, text source removed +0.034, no weather source +0.049, and without radar slots −0.020 (better, just beyond the 0.018 spread); not meaningful: without text slots +0.003, radar source removed −0.012, no destination weather +0.030 (spread 0.036). Winter validation only (7 storm days): radar raises the storm-day predictions (12.4 vs 11.0 min) without ranking better |
| 2026-11 | **XGBoost + compressed embeddings (production challenger):** one exact PCA per embedding table (METAR and TAF decoded-sentence MiniLM, radar ResNet18), fitted on the distinct units used by training flights only (each unit once; units sharing a cached text repeat its row), 16 components (fixed in advance), each direction's sign fixed; applied to the 6 slots = 96 inputs `x_pca_<slot>_<k>` next to the 82; a missing slot = NaN components. Same settings as `main_2024_2025` (minutes B10, chance C8, next leg B10), early stopping on validation, every training row; the training matrix is given to XGBoost in chunks of 500,000 rows (`boosting.FrameChunks`), float32 | A PCA fitted on validation units would use validation data to build an input. Chunks keep XGBoost from making a full float copy of 178 inputs × 4.56 M rows next to the table; on a hand-made check the chunked matrix gives the same model as one table. The 16 components keep 89.5 % (METAR), 80.5 % (TAF) and 79.2 % (radar) of the variance. Peak working set 16.0 GB (the depth-10 histograms grow with the number of inputs; Windows paged other programs out), 23 min. Result: MAE 15.234, ROC-AUC 0.8166, next-leg MAE 16.345, slightly worse than XGBoost on every score although the trees put 4–11 % of their split gain on the new inputs |
| 2026-11 | **Production model: the equal-weight average of XGBoost (`main_2024_2025`) and the cross-attention fusion (`p4_cross_attention_s2026_v2`)** (production part of the fusion rule, applied by code in notebook 06 §3): minutes, chance of 15+ min and next-leg minutes averaged with weights 0.5 / 0.5 (`python -m src.models.production average`), with its own thresholds chosen on validation (best F1 0.295, cheapest cost 0.150) | Rule written in `docs/learning_log.md` before any fusion run: XGBoost stays unless a challenger's 95 % day-block interval of MAE(challenger) − MAE(XGBoost) on validation is entirely below 0; several passing → the lowest validation MAE. Fusion − XGBoost −0.160 min [−0.199, −0.115] (passes), XGBoost + compressed embeddings +0.024 [+0.013, +0.035] (does not), average −0.200 [−0.220, −0.179] (passes, lowest MAE 15.009). The average also ranks better than XGBoost beyond luck (ROC-AUC 0.8204 vs 0.8174, +0.0030 [+0.0024, +0.0035]) and has the lowest next-leg MAE (16.100), storm-day MAE (20.62) and cost (94.8 per 1,000 flights); XGBoost stays better calibrated (ECE 0.0060 vs 0.0072). The gain is small: 0.2 min per flight (1.3 % of XGBoost's MAE). Serving it needs both models |
| 2026-11 | **Freeze before the test months: `results_dir/phase4_freeze.json`** (`python -m src.models.production freeze`, checked by `verify`): 81 models (4 Phase 2, 12 Phase 3 validation models, XGBoost + compressed embeddings, the average, 63 version-2 fusion runs), each with every file it needs and its SHA-256 (315 files, 306 MB), its validation thresholds (best F1, cheapest cost) and ECE, short settings, and the production flag; plus the hashes of the frozen encoder weights (MiniLM, ResNet18, EfficientNet-B0, ConvNeXt-Tiny, small CNN, radar scale), of the code, and the fusion rule text. Summer-window and superseded first-version runs are not listed | Every choice is made on validation and fixed before the test months are opened once (Golden rule 3, the fusion rule). The freeze refuses a missing run, a model scored outside the validation months, a summer or superseded run, or anything but one production model; a data test re-hashes every file. Part 3 builds the test-month units and caches with the same frozen encoders and scores all 81 models at once |
| 2026-12 | **The test months were opened once, on 2026-12-01 at 13:12 (freeze: 10:52 the same day), and all 81 frozen models were scored on them with their frozen thresholds; nothing was retrained, tuned or re-chosen.** Order enforced by code: the freeze verifies; the part-3 code rebuilds the inputs of the last validation month and must match the frozen ones; the test-month units, MiniLM text caches, radar caches of the 4 frozen encoders (frozen radar scale) and rotation legs are built into a new folder (`<phase3_dir>/test_months/`); the freeze verifies again; every frozen model is re-scored on validation by the test scoring code and compared with its saved predictions; the one-time marker `results_dir/phase4_test_opened.json` is written before the first test row is read; the test results go to `results_dir/<run>/test/` (written once) with one MLflow run per model (experiment `phase4_test`). `allow_test=True` appears only in `data.py`, `test_inputs.py` and `test_scoring.py` | One look at the test months must stay one look (Golden rule 3, the fusion rule). The re-score proves that the scoring code is the frozen behaviour: 81 of 81 models bit-identical on validation, networks included, and the frozen thresholds give back every saved validation score exactly; the rebuilt validation month had identical units, rotation legs and embeddings, the 217 frozen input files were unchanged, the rotation legs of every test month had 0 mismatches with Gold. Result (184 days, 1,181,748 flights, 26.7 % late; `docs/results.md` §19): production average MAE 17.263 vs XGBoost 17.563 min (−0.300, 95 % day-block interval [−0.313, −0.288]), ROC-AUC 0.8450 vs 0.8422, the best calibration (ECE 0.0037) and the lowest cost (94.7 per 1,000 flights); the fusion alone 17.261 (average − fusion +0.003, within the noise). Cross-attention − late fusion −0.030 [−0.046, −0.012], as on validation. In summer every weather input together is worth 0.205 min (0.049 in winter) and the radar source and destination weather become meaningful, through the parsed numbers; the text and image embeddings still add nothing. Reported, never used to choose |
| 2026-12 | **Error analysis on the test months (part 4) reads the Gold test rows, read-only.** `src/models/report_errors.py` is the fourth and last file allowed to lift the test lock (with `data.py`, `test_inputs.py`, `test_scoring.py`): it reads the saved test predictions, `phase4_test_flights.parquet` and a few Gold columns of the test months (local hour, buffer, previous leg, known delay, origin radar at `T_pred`; the BTS cause columns and the aircraft-swap details as analysis only), refuses before the one-time marker or if a frozen model has no test results, and never writes a file (a hand-made test snapshots every file around a full run; a scan finds no write call). Groups fixed in the code (storm / clear day, hub, month, morning before 12:00 / midday 12:00–16:59 / evening, buffer under 45 / 45–89 / 90+ min / no valid previous leg, previous-leg status, radar gap); every test flight falls in exactly one group of each (tested). Worst flights = largest absolute error of the production model, equal errors ordered by flight key; one reason per flight by a fixed order (event day, 60+ min known at `T_pred`, aircraft-swap pattern, largest BTS cause) | The test months are spent: describing where the frozen models fail cannot change a choice, and none is made (Golden rule 3). Describing the failures needs what the predictions files do not hold (the flight's situation at `T_pred` and, for analysis only, what BTS recorded after the flight). One read-only module keeps the test lock auditable. Result (`docs/results.md` §20): the average beats XGBoost in every month, hub, time of day, buffer length and previous-leg status (except the 493 flights without any previous leg, +0.03 within the noise), by 0.18–2.11 min; it is level with the fusion (+0.003). The 1.8 % of flights 3 h late or more cause 26.5 % of the error; the 20 worst left 26–73 h late (18 American Airlines), 14 after an airline problem and 6 with the aircraft-swap pattern, none with 60 min or more of delay known at `T_pred` (6 of the 20 had an alert). Radar helps on summer storm-day afternoons through the radar numbers (+0.32 min when the source is removed), not through the images |
| 2026-12 | **CI on GitHub without data, and pinned versions.** `.github/workflows/ci.yml` runs ruff and the 512 hand-made tests (`python -m pytest -m "not data"`) at every push to `main` and every pull request (Ubuntu, Python 3.12). `requirements.txt` pins every listed package to the version the results were made with, and Python 3.12 or later is required. The CI first installs the CPU build of the pinned torch and torchvision, so that `requirements.txt` does not bring the GPU build | The data, caches and saved results (about 90 GB) are not in the repository, so the 21 tests marked `data` run on the author's machine only; the hand-made tests need no data, no GPU and no model download. Without pins, a new release of a package could change a result or break the CI while the code stays the same. numpy 2.5.4 and xgboost 3.4.1 do not support Python 3.11. On Linux the default torch package is the GPU build (several GB), useless on a machine without a GPU. **Limits:** a green badge means that the rules hold on hand-made cases, not that the results were reproduced; the packages that the listed ones depend on are not pinned, except `transformers`, which computes the text embeddings |
| 2026-12 | **Databricks, Kaggle and Colab not used.** Silver and Gold are built with DuckDB and Python on one PC (about 45 minutes for the 32 months; the build logs add up to about 90 minutes, because several parts run at once), and the deep models were trained on its GPU. The four 2026-10 rows about these tools are marked "superseded". A Databricks test stays planned, as an option: a few Gold SQL steps for one month (July 2025) run in Spark SQL and compared with the local tables | One PC was enough |
| 2026-12 | **An API that predicts one flight, without a second version of the rules.** `src/api/` (FastAPI) turns a request of raw facts (schedule, the aircraft's earlier flights, METAR / TAF texts, radar PNGs, 5 counts of flights at the airports) into small tables shaped like Silver, with the Silver functions, then calls the functions that built the training data (`gold.gold_month`, `gold.build_legs`, `rotation.rotation_legs_month`, `units`) and the two frozen models. What was not known at `T_pred` minus the margin of its source never enters a table; the answer lists it. Weather and radar are optional. The service reads one folder, the bundle (`python -m src.api.bundle` → `<data_dir>/serving/`, 196 MB): model files checked against `phase4_freeze.json`, SHA-256 of every file checked at each start | Rules written twice drift apart without any error. **Check:** 200 validation flights sent as requests (schedule and delays from the BTS columns of Silver, weather and radar from the raw files): the 79 inputs computed by the service are identical to Gold, and XGBoost too; the average differs by at most 0.023 min and 0.0002 in chance (CPU against GPU rounding). The 5 other inputs are counts given by the caller: counted as the request describes them, they equal Gold on the 327,798 validation flights before 28 February. **Traps:** a flight that was due and has not left has no delay; left empty, it would read `no delay data`, never seen in training (UA 374 on 2026-02-07: chance 0.46 instead of 0.98), so it becomes `late, still on the ground`. The usual minute of a station's METAR is saved in the bundle, a request is too short to find it. Two forecasts can be issued at the same minute (about 3,000 times in the data): the last one of the list counts. **Limits:** the caller must count flights as BTS does (US domestic flights of the reporting airlines) and send at least the aircraft's last flight, even from the day before: a flight without any was 0.07 % of the training flights. Nothing is downloaded live |
| 2026-12 | **What the API refuses, and what it passes over.** Refused with a 422 that names the fact: a request sent before `T_pred` (the answer says from what time); a METAR whose text carries another station, or another day, hour and minute, than the request; the same earlier flight twice; a delay outside −1,440 to 10,080 min, a count above 1,000, a date or a time outside December 2023 to 2099. Passed over and listed in `ignored`, so that the one before is used: a TAF with a first or FM group without wind and visibility, or with a text that stops the parser (`1/00SM`), and a METAR that says `NIL`. Skipped and listed: an earlier flight in the repeated or missing hour of a clock change, as in Gold. The `=` that ends a bulletin is removed. The service also refuses to start when a file was added to the bundle | Each of these mistakes gave another prediction without a word, or a server error. Sent too early, a flight of the aircraft that is not due yet was read as late: 61 min and a chance of 0.92, against 3 min and 0.18 once it has left on time. With `+TSRA=`, the storm of a forecast was lost (147 min instead of 188). **The rules on the history before March 2026:** of 7,453,062 METARs, one is refused (a garbled text) and 3,370 have no station and time, which is accepted; of 5,644,817 first and FM groups, 36 have neither wind nor visibility, all empty bulletins; over 15,139,720 flights, the delays go from −128 to 4,352 min, and 7 times the same flight appears twice for one aircraft, each time cancelled and flown under another number (the caller sends the one that flies) |
| 2026-12 | **The API in a Docker image that anyone can build from the public repository.** The `Dockerfile` (`python:3.12-slim`) installs the 21 packages of `requirements-api.txt` in their CPU builds, copies `src/` and `sql/`, and takes the bundle from a file of the GitHub Release `models-v1` (143 MB): the build stops if its SHA-256 is not the one written in the `Dockerfile`. The service runs as a user that is not root and cannot change the code or the models. `.dockerignore` excludes everything, then allows `requirements-api.txt`, the `.py` files of `src/` and the `.sql` files of `sql/`. `requirements.txt` includes `requirements-api.txt`, so each version is written once. At every push, a second CI job builds the image, starts it with `--network none` and compares its answers to the three example requests with the known ones, with the tolerances of `tests/test_api.py` (0.1 min, 0.002 in chance, 0.2 min for the next flight) | The dataset, the caches and the results (about 90 GB) are on one PC: without the models, nobody else could run the API. They are too large for git (196 MB), and the SHA-256 ties each version of the code to its models. `--network none` shows that the image holds everything the service needs. On Linux, `xgboost` brings a GPU library of 207 MB: the image takes `xgboost-cpu`, the same version without it, and PyTorch from its CPU index. **Public since then:** the trained models, two encoders of other projects (MiniLM, Apache 2.0; the ResNet18 of torchvision, BSD 3-Clause, trained on ImageNet), whose licences are in the archive, and the data of three validation flights. **Limits:** the image is built by each user, not published in a registry; the packages that the 21 ones need are not pinned, so a later build can differ; the demo is not in it |
| 2026-12 | **The reasons of a prediction = the contributions of XGBoost (its SHAP values), added up in 8 groups of facts, in the answer of the API.** `src/explain/reasons.py` explains the chance of 15+ min late (model `late15`), half of the production average. Every input is in one group (previous flights, planned ground time, delays known at the origin, traffic, weather and radar at the origin, the same at the destination, date and time, airline and route); the groups and the base add up to the raw prediction. The strongest group comes first, with at most 3 facts that push the same way and weigh at least a fifth of its strongest one. The answer gives the chances of the two models and warns when they are more than 0.2 apart. `python -m src.explain.global_view` prints the same groups over the validation flights (`docs/results.md` §21) | XGBoost computes the contributions itself (`pred_contribs=True`): no package to add, `serving/` and the release `models-v1` unchanged, about 0.05 s more for a prediction of about 1.8 s. The fusion is not explained: on the 333,366 validation flights the correlation of the two chances is 0.965, they are more than 0.2 apart on 1.7 % of the flights and 6.9 % of the alerts, and XGBoost alone gives 95.7 % of the alerts of the average at the same threshold (0.295). **Choices:** the facts are written from the values XGBoost read, so what only the fusion reads (the temperature, the kind of precipitation) or what this model does not read (the destination, §23 row "x_dest") is never a reason; a source without data is one fact, "missing", because its empty inputs move the model too and would otherwise read as "no storm"; the facts of the answer and the reasons read the same row, so a fact has one value (read from two number types, 1 late departure of 40 was 2 % in one place and 3 % in the other); a previous flight that has landed shows its two delays, because the model weighs its departure delay more; the number of departures of the last 2 hours is in "traffic", because its contribution follows the hour of the day (correlation 0.89), not the known delays (0.22). **Limits:** a reason is what moved the model, not a proven cause; inputs that go together share their contributions; a few sentences stay surprising because the model works that way (20 on the 33,337 flights of §21: a previous flight that had left 1 to 18 min late and landed at least 15 min late still lowers the chance); "missing" can stand for a place (94 % of the flights without a destination radar image go to 13 airports outside the composite) |
| 2026-12 | **The written explanation: our own text by default; on request an LLM words the reasons, and only them; one check for both.** `src/explain/briefing.py` writes the first sentence (the prediction) and the last one (the next flight), turns the reasons into a small fact sheet in plain words, and writes their sentences with a template. With `POST /predict?llm=true`, `src/explain/llm.py` asks `openai/gpt-oss-120b` (Groq) to word the same sheet: one call, strict JSON schema, temperature 0, low reasoning effort, 15 seconds, no second try. Its sentences are checked before they are shown; ours pass the same check in the tests and in the measures. A refused sentence, a missing key, a slow answer or any error gives our text and a note. **This changes step 5.2: the decoded weather texts are not given to the LLM** | A text with a wrong fact must never be shown, so the LLM is not trusted: it cannot add anything, only link the facts it receives. The template needs no key and no internet, so the tests, the CI and the Docker trial need neither. **Why the LLM writes only the reasons:** in a first version it wrote the whole text, and in 60 texts of 60 its first and last sentences were exactly ours. Groq no longer receives the flight number or a predicted number. **Why no decoded weather text:** it holds the temperature and the kind of precipitation (snow, freezing rain). The reasons explain XGBoost, which never read them: a text that names them would give a reason that the model did not have. **Why locked words:** looking only for the numbers would accept a true number on the wrong fact ("landed 4 min early" for "left 4 min early"), and a list of forbidden causes would always miss one. Here the words that hold a fact, and the name of the reason, are copied as they are, and every other word must be in the facts or in a short list. Whole sentences are not locked: the LLM could only stick them together. The first version still accepted a number moved to another flight (2,847 of 4,709 such mistakes): since then, only the words of the fact and a few links may stand between its locked parts. **Why our code gives the verb and the link:** the LLM wrote "the traffic also raise" and "also" for a reason that goes the other way, and no rule of its instruction prevented it; both are now in the sheet, and a wrong one is refused. **Choices:** 4 sentences at most, so 2 reasons next to the next flight, and one of each side when they go both ways (for 20 % of 12,000 validation flights, the only reason of the other side comes third); 2 facts at most for each reason; a previous flight that does not connect is told once, because this same fact raises the chance in one group and lowers it in another; a reason that tells only missing sources is "the missing weather data", because the model reacts to their absence; the numbers of the text are the rounded ones of the answer; the LLM is called after the lock of the predictor, so a slow answer blocks nobody; the key is given with `auth=`, because `requests` otherwise prefers the login of a `.netrc` file; `requests` was already in the image: no new package. **Measures** (validation, `docs/results.md` §22): 6,000 texts of the template of 6,000 pass, 47,443 mistakes of 47,443 are refused; the texts of the LLM are to be measured on 60 new flights. **Limits:** the check cannot judge the English; the free tier allows 100 calls a day |
