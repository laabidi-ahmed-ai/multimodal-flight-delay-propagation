# Results

Model results, in the order they are produced. **So far: Phases 2 and 3, Phase 4
parts 1–4, and the explanations of Phase 5: validation numbers for every choice (+ the summer
window inside the training period for the weather encoders), then the frozen models scored once on
the test months (§19), where the production model fails on them (§20), which facts move the
predicted chance (§21, validation), and whether the written explanations can be trusted (§22,
validation).**
Validation = January–February 2026: 59 days, 333,366 departures from the 10 hubs (`label_ok`
rows: not cancelled, not diverted), 21.4 % of them late by 15 min or more. Test = March–August
2026: 184 days, 1,181,748 departures, 26.7 % late; opened once on 2026-12-01, after every model
and threshold was frozen, and every model was scored on it at the same time with the thresholds
chosen on validation.

Validation also chose the XGBoost settings, the number of trees (early stopping) and the alert
thresholds, so every validation number below is slightly optimistic. The test months (§19) give
the honest ones.

---

## How the numbers were produced

| Item | Value |
|---|---|
| Gold | 32 months (2024-01 → 2026-08), 165 columns; SHA-256 prefix of the Gold files `9bf9d720efedfd6a` (logged with every run) |
| Training rows | 4,563,583 `label_ok` hub departures of 2024–2025 (23.1 % late) |
| Validation rows | 333,366 (21.4 % late); includes the winter storm of 2026-01-24 → 27 (16,229 flights, 36.6 % late) |
| Inputs | the 84 Gold `x_` columns minus 2 that are constant in training (`x_o_metar_ok`, `x_o_taf_covered`) = 82; the 6 text inputs are categories with levels from the training rows only (destinations seen only in validation: LWB, PAH, SHD → missing) |
| Settings search | 6 settings = `x_dest` plain / regularised / removed × tree depth 8 / 10, on a fixed 25 % sample of the training rows (1,140,896 rows, seed 2026), scored on validation; the best setting of each model retrained on all training rows |
| XGBoost | `tree_method="hist"`, native categories, learning rate 0.1, subsample 0.8, colsample 0.8; minutes: `reg:absoluteerror`; late ≥ 15 min: `binary:logistic`; early stopping on validation (stop after 50 trees without an improvement of 0.01 min / 0.0001 ROC-AUC) |

Commands (repo root, inside the venv). Each run writes `<results_dir>/<run>/` (metrics, the
validation predictions, importance, settings, inputs, models) and one MLflow run in the
experiment `phase2_baselines`, with a nested run per model:

```
python -m src.models.train_baselines --experiment phase2_baselines --run-name main_2024_2025
python -m src.models.train_baselines --experiment phase2_baselines --run-name train_2025_only --train-start 2025-01 --train-end 2025-12 --settings-from main_2024_2025
python -m src.models.train_baselines --experiment phase2_baselines --run-name summer_backtest --train-start 2024-01 --train-end 2025-05 --eval-start 2025-06 --eval-end 2025-08 --settings-from main_2024_2025
python -m src.models.train_baselines --experiment phase2_baselines --run-name summer_backtest_no_weather --train-start 2024-01 --train-end 2025-05 --eval-start 2025-06 --eval-end 2025-08 --settings-from main_2024_2025 --no-weather
python -m src.transform.build_gold --chain-hours 24 --gold-dir chain_24h --force --workers 3
python -m src.models.train_baselines --experiment phase2_baselines --run-name main_chain_24h --gold-dir chain_24h --settings-from main_2024_2025 --with-next-leg --with-importance
python -m src.models.chain_check
```

`notebooks/04_baseline.ipynb` and `notebooks/04b_training_period_comparison.ipynb` read these
saved results; they never train.

---

## Phase 2 · Validation (January–February 2026)

### 1. Models vs simple rules

| Model | MAE (min) | MAE, late flights (min) | MAE, storm days (min) | ROC-AUC | PR-AUC | F1 | ECE |
|---|---|---|---|---|---|---|---|
| Constant (training median −1 min / training share late 23.1 %) | 18.42 | 68.4 | 26.2 | 0.500 | 0.214 | 0.352 | 0.017 |
| Naive upstream (delay of the aircraft known at `T_pred`) | 19.57 | 60.0 | 26.6 | 0.706 | 0.427 | 0.448 | – |
| Naive upstream + ground-time buffer | 17.45 | 61.8 | 24.6 | 0.599 | 0.357 | 0.352 | – |
| **XGBoost** (minutes model + chance model) | **15.21** | **50.7** | **20.9** | **0.817** | **0.643** | **0.584** | **0.006** |
| XGBoost + aircraft-swap details (size check only, never a candidate) | 14.19 | 46.9 | 19.5 | 0.829 | 0.685 | 0.607 | 0.007 |

- The XGBoost row is two models: the minutes model (MAE columns) and the chance-of-15+-min model
  (ROC-AUC, PR-AUC, F1, ECE). For the rules, the predicted minutes are also the score.
- Naive upstream: previous leg arrived → its arrival delay; in the air → its departure delay;
  late, still on the ground → the delay known so far; anything else → 0. Naive + buffer:
  max(0, upstream − (scheduled ground time − 30 min)), no slack when the buffer is missing.
  With the slack clipped at 0 (a buffer under 30 min adds nothing) it gives 17.46 min / 0.596.
- "Storm days" = days with a thunderstorm report at the origin (`aux_origin_storm_day`; 5,940
  validation flights).
- The minutes model predicts the typical delay: 83 % of its predictions are within 10 min of 0,
  while 7 % of the real delays exceed 60 min (56.8 % of the validation flights leave early).

### 2. Next leg of the same aircraft (propagation)

| Model | Flights (`next_label_ok`) | MAE (min) | MAE, late next legs (min) | ROC-AUC of the predicted minutes |
|---|---|---|---|---|
| Constant (training median) | 211,134 | 17.82 | 64.8 | 0.500 |
| XGBoost (inputs of this flight, known at its `T_pred`) | 211,134 | 16.30 | 53.5 | 0.740 |

### 3. Alerts and cost

Thresholds chosen on validation; the same thresholds are used unchanged in Phase 4. Cost per
1,000 flights = missed late flights × `cost_missed_delay` + false alarms × `cost_false_alarm`.
**The costs are stated assumptions** (config.yaml: 1 and 0.2), not airline figures.

| Alert rule | Threshold | Alerts per 100 flights | Precision % | Recall % | F1 | Cost per 1,000 flights (1 / 0.2) |
|---|---|---|---|---|---|---|
| No alert | – | 0.0 | – | 0.0 | 0.000 | 213.8 |
| Alert every flight | – | 100.0 | 21.4 | 100.0 | 0.352 | 157.2 |
| Naive upstream (best F1) | ≥ 0 min known | 52.9 | 31.5 | 77.9 | 0.448 | 119.8 |
| XGBoost (best F1) | chance ≥ 0.301 | 22.0 | 57.5 | 59.2 | 0.584 | 105.9 |
| XGBoost (lowest cost) | chance ≥ 0.167 | 36.1 | 44.0 | 74.2 | 0.552 | 95.6 |

Sensitivity: cost per 1,000 flights when a false alarm costs 0.1 to 1.0 (a missed delay = 1),
each rule with its own cheapest threshold on validation.

| False-alarm cost | No alert | Alert every flight | Naive upstream | XGBoost |
|---|---|---|---|---|
| 0.1 | 213.8 | 78.6 | 77.2 | 66.0 |
| 0.2 (stated) | 213.8 | 157.2 | 119.8 | 95.6 |
| 0.5 | 213.8 | 393.1 | 177.4 | 133.6 |
| 1.0 | 213.8 | 786.2 | 192.4 | 159.5 |

XGBoost is the cheapest rule for every assumed cost. The cheapest XGBoost threshold for the
stated costs (0.167) is the textbook value 0.2 / (1 + 0.2) for calibrated chances.

### 4. Calibration

ECE (10 bins of width 0.1) = 0.006: on average the predicted chance is 21.1 % and 21.4 % of the
flights are late. The largest gaps are in the bins 0.7–0.9 (predicted 0.75 / 0.85, observed
0.72 / 0.81).

### 5. Where the model is weaker (XGBoost)

| Flights in | Flights | Late % | MAE (min) | ROC-AUC |
|---|---|---|---|---|
| all validation | 333,366 | 21.4 | 15.21 | 0.817 |
| January 2026 | 168,974 | 22.3 | 16.14 | 0.819 |
| February 2026 | 164,392 | 20.5 | 14.25 | 0.815 |
| without the winter-storm days | 317,137 | 20.6 | 14.41 | 0.816 |
| winter-storm days (event day, 2026-01-24 → 27) | 16,229 | 36.6 | 30.76 | 0.800 |
| thunderstorm day at the origin | 5,940 | 32.4 | 20.87 | 0.820 |
| no thunderstorm at the origin | 327,426 | 21.2 | 15.11 | 0.817 |

Per hub (ROC-AUC / MAE min): ATL 0.799 / 13.5, CLT 0.822 / 16.1, DEN 0.824 / 12.9,
DFW 0.826 / 17.3, JFK 0.792 / 18.2, LAS 0.836 / 12.2, LAX 0.814 / 15.8, ORD 0.816 / 19.4,
PHX 0.820 / 13.2, SEA 0.785 / 12.8.

### 6. Inputs that matter (permutation importance on validation)

Each input shuffled 3 times; importance = mean drop of ROC-AUC (chance model) / mean rise of MAE
(minutes model). Gain importance is shown for comparison only.

| Rank | Input | ROC-AUC drop | Rank by gain | MAE rise (min) |
|---|---|---|---|---|
| 1 | `x_prev_dep_delay` (previous leg's departure delay) | 0.090 | 1 | 2.15 |
| 2 | `x_buffer_min` (scheduled ground time, valid links only) | 0.040 | 9 | 1.78 |
| 3 | `x_net_late_share` (share of the origin's recent departures known late) | 0.025 | 5 | 0.71 |
| 4 | `x_airline` | 0.021 | 15 | 0.60 |
| 5 | `x_net_n_flights` | 0.013 | 7 | 0.41 |
| 6 | `x_chain_max_known_delay` | 0.009 | 3 | 0.52 |
| 7 | `x_prev_status` | 0.009 | 2 | 0.14 |
| 8 | `x_dep_hour_local` | 0.007 | 4 | 0.30 |
| 9 | `x_origin` | 0.006 | 20 | 0.13 |
| 10 | `x_crs_elapsed_min` | 0.005 | 35 | 0.04 |

The 58 weather inputs of the chance model add up to a ROC-AUC drop of 0.009 (largest single one
0.0007: origin radar share ≥ 20 dBZ). In the minutes model `x_prev_known_min_delay` has the
largest gain but is third by permutation (MAE +1.18 min).

### 7. Settings search and x_dest (25 % training sample, scored on validation)

| Setting | `x_dest` | Depth | ROC-AUC (chance model) | MAE (min, minutes model) | Chosen for |
|---|---|---|---|---|---|
| A8 | plain category | 8 | 0.8113 | 15.373 | |
| B8 | regularised (`max_cat_threshold` 16, `min_child_weight` 50) | 8 | 0.8137 | 15.326 | |
| C8 | removed | 8 | **0.8140** | 15.333 | chance model |
| A10 | plain category | 10 | 0.8106 | 15.400 | |
| B10 | regularised | 10 | 0.8137 | **15.322** | minutes model (and next leg) |
| C10 | removed | 10 | 0.8125 | 15.349 | |

`x_dest` as a plain category (about 300 destinations) is the worst setting at both depths for
both models: the trees memorise airports (overfitting). Retrained on all rows: chance model C8,
390 trees; minutes model B10, 336 trees; next leg B10, 377 trees.

### 8. Aircraft-swap details: size check (never a candidate)

The same two XGBoost models with `aux_prev_break_reason_sched` and `aux_buffer_min_sched` added
(the only run where an `aux_` column may enter; MLflow tag `leak_check`): ROC-AUC 0.817 → 0.829
(+0.012), MAE 15.21 → 14.19 min (−1.02). This is what the swap details would add if their
decision time were known; it is not, so they stay out of the inputs (docs/project_plan.md §23).

### 9. Summer backtest (diagnostic only)

Validation is winter (an origin TAF thunderstorm in 0.3–0.4 % of its rows, 5–9 % in summer), so
it cannot show what the weather inputs are worth. Trained on 2024-01 → 2025-05, scored on
June–August 2025 (597,772 flights, 29.5 % late), number of trees from the main run, no
threshold; never used to choose a model.

| Flights | Model | Flights | ROC-AUC | MAE (min) |
|---|---|---|---|---|
| all | with weather inputs (82) | 597,772 | 0.8468 | 19.23 |
| all | without weather inputs (24) | 597,772 | 0.8405 | 19.40 |
| thunderstorm days at the origin | with weather inputs | 135,538 | 0.8598 | 27.19 |
| thunderstorm days at the origin | without weather inputs | 135,538 | 0.8476 | 27.88 |
| days without thunderstorm | with weather inputs | 462,234 | 0.8372 | 16.89 |
| days without thunderstorm | without weather inputs | 462,234 | 0.8344 | 16.92 |

The weather inputs add +0.006 ROC-AUC overall, +0.012 on thunderstorm days (MAE −0.69 min) and
+0.003 on the other days. Simple rules in the same window: constant MAE 25.37 min, naive
upstream ROC-AUC 0.723 / MAE 24.36 min.

### 10. Training period: 1 year vs 2 years

Rule written in `docs/learning_log.md` before any result: 2024 + 2025 is kept only if the 95 %
day-block bootstrap interval of MAE(2 years) − MAE(1 year) on validation is entirely below 0
(59 days resampled with replacement 1,000 times, seed 2026); otherwise 2025 only. Both runs use
the same function, inputs, settings (B10 / C8) and validation days.

| Training data | Training flights | Trees (minutes / chance) | MAE (min) | ROC-AUC |
|---|---|---|---|---|
| 1 year (2025) | 2,272,235 | 225 / 334 | 15.26 | 0.8157 |
| 2 years (2024 + 2025) | 4,563,583 | 336 / 390 | 15.21 | 0.8174 |
| difference (2 y − 1 y) | | | −0.051, 95 % interval [−0.067, −0.033] | +0.0017, 95 % interval [+0.0008, +0.0027] |

**Rule applied: the MAE interval is entirely below 0 → training keeps 2024 + 2025.** The gain is
small (0.05 min, 0.3 % of the MAE); the interval is narrow because both models score the same
flights, so the day-to-day luck mostly cancels out in the difference.

### 11. Chain threshold: 4 h vs 24 h

The chain threshold (`chain_break_ground_time_hours`) was set to 4 h from the July 2025
ground-time histogram, with a promised check against 24 h (docs/project_plan.md §23). Rule
written in `docs/learning_log.md` before the run: 24 h replaces 4 h only if the 95 % day-block
interval of MAE(24 h) − MAE(4 h) on validation is entirely below 0; otherwise 4 h stays.
The 24 h run reads a Gold copy built with 24 h (`gold_variants/chain_24h`, SHA-256 prefix
`64ff1c553fdb6336`): same 32 months, same rows and `label_ok` in every month and split, same
validation flight keys; same training months, inputs (82), settings (B10 / C8), early
stopping on validation. Only the links between legs change.

| Chain threshold | Trees (minutes / chance) | MAE (min) | MAE, late flights (min) | ROC-AUC | PR-AUC | ECE |
|---|---|---|---|---|---|---|
| 4 h (real Gold, main_2024_2025) | 336 / 390 | 15.21 | 50.68 | 0.8174 | 0.6426 | 0.0060 |
| 24 h (Gold copy, main_chain_24h) | 298 / 394 | 15.01 | 49.11 | 0.8256 | 0.6584 | 0.0052 |
| difference (24 h − 4 h) | | −0.197, 95 % interval [−0.232, −0.158] | −1.57 | +0.0082, 95 % interval [+0.0073, +0.0091] | +0.0158 | −0.0008 |

- **Inputs:** with 24 h, the share of `label_ok` flights with a valid previous link goes from
  76.3 % to 92.9 % (train) and 73.7 % to 91.4 % (validation); previous leg "arrived" at `T_pred`
  6.3 % → 22.4 % (train), "broken link" 23.7 % → 7.1 %; `x_buffer_min` missing 23.7 % → 7.1 %,
  median 64 → 69 min. Chains now run across overnight stops: mean `x_chain_leg_number`
  3.05 → 28.0, and `x_chain_max_known_delay` falls from #6 to #16 by permutation.
- **Morning flights** (local departure before 09:00, 60,026 flights, 11.6 % late): ROC-AUC
  0.698 → 0.732, MAE 12.14 → 12.03 min; later flights (273,340): 0.826 → 0.832, 15.88 → 15.67.
- **Next leg:** compared only on the 211,134 validation flights with a next-leg label in both
  Golds (every 4 h label is also a 24 h label; the 24 h Gold has 101,928 more, 313,062 in all):
  MAE 16.30 → 16.25 min.
- Top inputs of the 24 h chance model (ROC-AUC drop; 4 h in brackets): #1 `x_prev_dep_delay`
  0.105 (0.090, #1), #2 `x_buffer_min` 0.062 (0.040, #2), #3 `x_net_late_share`, #4
  `x_airline` (both unchanged), #5 `x_prev_status` (#7), #6 `x_net_n_flights` (#5), #7
  `x_origin` (#9), #8 `x_dep_hour_local` (#8), #9 `x_crs_elapsed_min` (#10), #10 `x_distance`
  (#11).
- At the thresholds chosen on validation: best F1 0.584 → 0.600, cost per 1,000 flights at the
  stated costs 95.6 → 92.9.

**Rule applied: the MAE interval is entirely below 0 → 24 h replaces 4 h.** Not applied yet:
the real Gold, step 2.4 and notebooks 04 / 04b still use 4 h; switching needs config.yaml
changed, the real Gold rebuilt and step 2.4 retrained (a separate decision, docs/project_plan.md
§23). Caveat for that decision: BTS `Tail_Number` is the aircraft that really flew, and a swap
during a long stop at the same airport is invisible in the schedule; 24 h accepts many more of
those long stops (4–24 h) as valid links.

**Decision (2026-11-27): 4 h kept.** Where the 24 h gain comes from: the validation flights
split into four groups by their previous-leg link (aircraft-swap pattern =
`aux_prev_break_reason_sched` `ground_too_short` / `airport_mismatch` in the real Gold; the
other groups from `x_has_prev` in both Golds), same saved predictions as the table above.

| Group | Flights | Late (≥ 15 min) | Mean predicted chance, 4 h → 24 h | MAE (min), 4 h → 24 h |
|---|---|---|---|---|
| swap pattern | 20,727 | 61.1 % | 41.5 % → 54.5 % | 61.19 → 57.97 |
| stop of 4–24 h (broken with 4 h, valid with 24 h) | 59,024 | 15.5 % | 20.5 % → 14.9 % | 14.76 → 13.90 |
| valid in both | 245,696 | 19.3 % | 19.3 % → 19.2 % | 11.21 → 11.30 |
| broken in both | 7,919 | 26.8 % | 28.9 % → 40.7 % | 22.27 → 26.00 |

- With 4 h, the overnight-stop flights share `broken link` with the swap flights, so the model
  overrates them (20.5 % predicted vs 15.5 % real).
- 24 h moves them out of `broken link`, which helps them, but leaves `broken link` as a swap
  flag (training rows: 57 % late with 24 h vs 28 % with 4 h). It leaks the aircraft swap
  (docs/project_plan.md §23).
- So the swap flights gain, and the flights still broken are now overrated (40.7 % predicted
  vs 26.8 % real).
- All non-swap flights together (312,639): MAE 12.16 → 12.16, difference +0.003 min, 95 %
  day-block interval [−0.020, +0.024].

On the flights without the swap leak the rule written beforehand gives 4 h. This matches
notebook 01, "Does a late arrival still make the next leg late?": after a late arrival, the extra
chance that the next leg leaves late is +11.6 points at 3–4 h, +4.1 at 4–5 h and about 0 at 6–12 h
(+4.2 points again at 12–24 h, 21,711 links).

### 12. Runtime and peak memory (16 threads, 23.7 GB RAM)

| Run | Total | Full models (training time each) | Peak memory |
|---|---|---|---|
| main_2024_2025 (search + 5 full models + importance) | 40 min | minutes 252 s, chance 211 s, next leg 176 s, size checks 243 s / 212 s; search 12 fits ≈ 13 min; importance 240 s + 279 s | 9.9 GB |
| train_2025_only | 4 min | minutes 108 s, chance 109 s | 7.0 GB |
| summer_backtest | 5 min | minutes 138 s, chance 105 s | 8.7 GB |
| summer_backtest_no_weather | 3 min | minutes 92 s, chance 64 s | 7.0 GB |
| main_chain_24h (3 full models + chance-model importance) | 15.5 min | minutes 243 s, chance 214 s, next leg 231 s; importance 215 s | 12.5 GB |

The 24 h Gold copy itself took 738 s to build (32 months, 3 workers; 899 MB on disk).

---

## Phase 3 · One model per modality (validation + summer window; steps 3.1–3.3)

Same validation flights (333,366), same training rows (4,563,583), same Gold
(`9bf9d720efedfd6a`). Every Phase 3 model has the same network shape (`src/models/neural.py`:
two hidden layers 512 / 256, a 128-number embedding, a minutes head trained with L1 and a
late ≥ 15 min head trained with binary cross-entropy) and the same training rules (AdamW,
batch 4,096, early stopping on the validation loss after 3 epochs without improvement, the
weights of the best epoch kept). Models differ only by their inputs. Experiment
`phase3_unimodal` in MLflow; results in `results_dir/p3_*/`.

**Step 0 (rule first):** the text and radar comparison runs refuse to start until the selection
rule of the image and text encoders is written in `docs/learning_log.md` (heading containing
"encoder"). Written on 2026-11-29, before any text or radar model was trained: frozen ResNet18
and the decoded sentence are the defaults; the small CNN (resp. raw text) replaces its default
only if the 95 % day-block interval of MAE(challenger) − MAE(default) is entirely below 0 on
the **summer window** (train 2024-01 → 2025-05, evaluate 2025-06 → 08) and the same difference
on validation is not entirely above 0. Text vs parsed numbers and radar images vs radar numbers
are reported, not used to decide (docs/project_plan.md §23). Addendum written on 2026-11-30,
before its check: the text form used in the fusion is decided between the decoded sentence and
the raw text without station id and times ("raw stripped"), same conditions (§15). Addendum 2,
written before those runs: EfficientNet-B0 and ConvNeXt-Tiny are each compared with ResNet18
under the same rule; if several image challengers pass, the lowest summer MAE wins (§15). The
frozen-encoder caches below use no label.

### 13. Tabular MLP vs XGBoost

The 82 inputs of XGBoost, with the explicit NaN encoding of `src/models/tabular.py` (fitted on
training rows only): 76 numbers (clipped to their training 0.1–99.9 % range, standardised) +
12 "reported" flags (gust / ceiling: NaN = none; fill 0 for gust, the highest training value
for ceiling) + 54 "missing" flags (every nullable input of the Gold spec; fill = training
median) + 6 category embeddings (levels from training; code 0 = unseen = a zero vector).

| Validation (333,366 flights) | Tabular MLP | XGBoost |
|---|---|---|
| MAE (min) | **15.13** | 15.21 |
| MAE late flights (min) | 52.09 | **50.68** |
| MAE origin storm days (min) | 20.78 | 20.87 |
| ROC-AUC | 0.8168 | 0.8174 |
| PR-AUC | 0.641 | 0.643 |
| ECE | 0.0097 | 0.0060 |
| Best-F1 threshold / precision / recall / F1 | 0.280 / 56.8 % / 59.8 % / 0.582 | 0.301 / 57.5 % / 59.2 % / 0.584 |
| Cost per 1,000 flights (cheapest threshold) | 96.1 | 95.6 |
| Predictions within 10 min of 0 | 85.6 % | 83.1 % |

- MLP − XGBoost, day-block bootstrap (59 days, 1,000 resamples): MAE −0.081 min, interval
  [−0.117, −0.044]; ROC-AUC −0.0007, interval [−0.0017, +0.0003] (within day-to-day luck).
- The lower MAE is not a better model everywhere: the MLP keeps even more predictions near 0,
  so it misses the late flights by 1.4 min more. The chance of a 15+ min delay is ranked as well
  as by XGBoost, slightly less calibrated.
- Training: best epoch 10 of 13, 235 s on the GPU (≈ 18 s per epoch); run 331 s in total, peak
  9.8 GB RAM; MLflow run `4a922dad7edc4b71b4faf39ce7998abd`. The per-flight 128-number embeddings
  (`embeddings_train.parquet` 502 MB, `embeddings_validation.parquet` 36 MB) were saved but never
  used: the fusion trains this part again.

### 14. Text and radar units and frozen-encoder caches

| Item | Value |
|---|---|
| Units (train + validation, `python -m src.models.units`, 429 s) | METAR 1,948,213 reports (train 1,808,834 / validation 139,387); TAF 1,173,892 sets of groups in force, from 7,251,406 (station, product, target time) targets; radar 1,775,788 triples with all 3 frames ok |
| Text caches (frozen all-MiniLM-L6-v2, fp16 on the GPU; distinct texts embedded once) | METAR raw 1,948,209 texts in 464 s (1.41 GB); METAR decoded 508,151 in 98 s (369 MB); TAF raw 753,117 in 99 s (546 MB); TAF decoded 215,024 in 39 s (156 MB) |
| Slots present (train / validation) | origin METAR and TAF 100 %; destination METAR 99.96 / 99.97 %; destination TAF 99.54 / 99.56 %; origin radar 99.79 / 99.38 %; destination radar 97.34 / 96.78 % (the rest is masked) |
| Radar cache, frozen ResNet18 ImageNet (128 px, fp16 on the GPU, `python -m src.models.embed radar --encoder resnet18`) | 1,775,788 units in 2,654 s (6 worker processes read the crop files: the reading, not the GPU, sets the pace), 512 numbers per unit, 1.43 GB in 27 month files; 0 masked pixels; scale from 3,000 random training units: mean −27.97 dBZ, std 14.00; every flight's unit has a row (checked) |
| Small-CNN training sample (`python -m src.models.radar_cnn sample`, no label) | 100,000 training + 20,000 validation flights with at least one usable radar side (seed 2026) → 173,497 radar units stored as uint8 triples (8.53 GB), 368 s; 6 random rows and 10 all-clear-sky rows re-read identical; origin side present 100 %, destination 97.5 % (train) / 97.1 % (validation) |
| Small CNN encoder `small_cnn` (`python -m src.models.radar_cnn train`) | trained on that sample, early stopping on its 20,000 validation flights: kept epoch 2 of 5 (validation sample: MAE 18.54 min, ROC-AUC 0.528); 839 s, ≈ 145 s per epoch (one CPU core decoding the images sets the pace, not the GPU); MLflow run `cdb2cc692b81484eb99c8e3631713e75` |
| Its summer twin `small_cnn_summer` (`--variant small_cnn_summer`) | `small_cnn` learned from 13,168 flights of June–August 2025 (13.2 % of its sample), the summer evaluation window, so the summer runs use a twin: 100,000 training flights of 2024-01 → 2025-05 only (0 in the window) + the same 20,000 validation flights, seed 2026 → 161,544 units, 7.94 GB, 210 s; trained exactly 2 epochs (the best epoch of `small_cnn`; the validation flights are only reported: ROC-AUC 0.525), 335 s; MLflow run `49f3c23d20924bcb944159bd02d6703f` |
| Encoder check (every text / radar run, `metrics.json` → `encoder_check`) | flights of the evaluation window an encoder learned from: 0 for every run (MiniLM and ResNet18: no flight at all; `small_cnn` on validation: 0 training flights, its 20,000 early-stopping flights are validation flights, as for every model; `small_cnn_summer` on the summer window: 0). `small_cnn` on the summer window is refused |
| Radar scale and the summer window | the dBZ scale shared by every encoder (3,000 random training units) includes 392 units of June–August 2025; from the 2,112 units of 2024-01 → 2025-05 alone it would be −27.83 / 14.12 dBZ instead of −27.97 / 14.00. No label is involved; the scale is kept for every encoder and window |
| Small-CNN radar caches (`python -m src.models.embed radar --encoder small_cnn small_cnn_summer`: one reading pass for both) | 1,775,788 units each, 128 numbers per unit, 0 masked pixels, 2,436 s for both; 347 MB (`small_cnn`) / 368 MB (`small_cnn_summer`) |
| EfficientNet-B0 and ConvNeXt-Tiny caches (addendum 2; `python -m src.models.embed radar --encoder efficientnet_b0 convnext_tiny`: one reading pass) | torchvision ImageNet weights from download.pytorch.org: `efficientnet_b0_rwightman-7f5810bc.pth` 21,444,401 bytes (5.3 M parameters), `convnext_tiny-983f1562.pth` 114,419,221 bytes (28.6 M); last classification layer removed → 1,280 / 768 numbers per unit; same 128 px triples and radar scale as ResNet18. 1,775,788 units each, every flight's unit has a row (checked), 0 masked pixels; 3.87 GB / 2.49 GB; the pass took 3,231 s (≈ 130 s per month; the dBZ conversion is now done once per batch for all encoders). GPU speed at 128 px: ResNet18 5,837 images/s, EfficientNet-B0 3,248 (float16) / 2,171 (float32), ConvNeXt-Tiny 1,717 |
| EfficientNet-B0 computed in float32 | on 512 real triples, EfficientNet-B0 in float16 differs from float32 by 18 % on average (lowest cosine 0.43; some features reach ~800): its float16 embeddings would be noise. ResNet18 and ConvNeXt-Tiny: 0.1–0.2 %, cosine 1.0000 (the existing ResNet18 cache is fine). So EfficientNet-B0 is computed in float32 (batch-size effect 0.9 % on average, lowest cosine 0.9993) and stored in float16 like every cache (cosine 0.9999998); ConvNeXt-Tiny stays float16 |
| What the references see that the texts / images do not | the parsed-numbers reference (`weather_numbers`, all METAR / TAF `x_` inputs) also has the report age and the TAF kind, which the texts do not carry; the radar-numbers reference uses a side even with 1–2 usable frames, while the image models mask a side unless all 3 frames are ok |
| Why the decoded sentence adds the weather groups and the temperature of the text | the Silver fields keep one "precipitation" flag and no temperature; in validation 5.4 % of the METAR reports have snow, ice pellets or a freezing phenomenon = 55 % of the reports with a precipitation word (train 21 %), and 28.9 % are at or below 0 °C (train 7.6 %) |

### 15. Each modality alone: validation and summer window

Same network and training rules as §13. Summer runs: trained on 2024-01 → 2025-05 (3,209,193
flights), scored on June–August 2025 (597,772 flights, 92 days, 29.5 % late), with the number of
epochs of their validation run (nothing chosen on the window); the small-CNN summer run uses
`small_cnn_summer` (§14). Constant and XGBoost come from the Phase 2 runs on the same flights.

| Model | Validation MAE (min) | ROC-AUC | PR-AUC | Storm-day MAE | Summer MAE (min) | ROC-AUC | PR-AUC | Storm-day MAE |
|---|---|---|---|---|---|---|---|---|
| Constant | 18.42 | 0.500 | 0.214 | 26.17 | 25.37 | 0.500 | 0.295 | 37.91 |
| XGBoost, all 82 inputs | 15.21 | 0.8174 | 0.643 | 20.87 | 19.23 | 0.8468 | 0.759 | 27.19 |
| XGBoost without weather inputs | – | – | – | – | 19.40 | 0.8405 | 0.752 | 27.88 |
| Tabular MLP (82 inputs) | 15.13 | 0.8168 | 0.641 | 20.78 | – | – | – | – |
| Text: raw METAR / TAF (MiniLM) | **18.20** | **0.6180** | 0.312 | 25.57 | **24.33** | **0.6722** | 0.468 | 34.70 |
| Text: raw stripped, no station id / times (MiniLM) | 18.26 | 0.5993 | 0.299 | 25.32 | 24.49 | 0.6566 | 0.454 | 35.04 |
| Text: decoded sentences (MiniLM) | 18.28 | 0.5934 | 0.293 | 25.45 | 24.53 | 0.6588 | 0.454 | 35.04 |
| Text reference: parsed weather numbers | 18.29 | 0.5857 | 0.288 | 25.21 | 24.61 | 0.6479 | 0.448 | 35.14 |
| Radar: ResNet18 ImageNet (frozen) | **18.36** | 0.5732 | 0.268 | 25.81 | **24.61** | 0.6388 | 0.442 | 35.26 |
| Radar: small CNN from scratch | 18.39 | 0.5474 | 0.250 | 25.99 | 24.68 | 0.6260 | 0.440 | 35.36 |
| Radar: EfficientNet-B0 ImageNet (frozen) | 18.47 | 0.5699 | 0.257 | 25.98 | 25.04 | 0.6155 | 0.398 | 36.67 |
| Radar: ConvNeXt-Tiny ImageNet (frozen) | 18.38 | **0.5749** | 0.268 | 25.42 | 24.68 | **0.6394** | 0.441 | 35.43 |
| Radar reference: radar numbers | 18.41 | 0.5324 | 0.237 | 26.19 | 24.73 | 0.6117 | 0.426 | 35.27 |

- In summer every text and radar model beats the constant (raw text −1.04 min, ROC-AUC 0.67).
  In winter the gaps are small: the best (raw text) misses by 0.22 min less than the constant,
  the radar-numbers reference is level with it (18.41 vs 18.42 min), not better, although it
  ranks the flights a little (ROC-AUC 0.532), and EfficientNet-B0 is worse than the constant
  (18.47 min; ROC-AUC 0.570). Weather alone explains little of a flight's
  delay; the aircraft and the airport state (tabular inputs) explain most of it.
- Thunderstorm days at the origin (validation, 5,940 flights): every weather model ranks the
  flights better there than on clear days (raw text ROC-AUC 0.668 vs 0.615, ResNet18 0.629 vs
  0.570, parsed numbers 0.639 vs 0.582).
- Summer calibration is worse (ECE 0.027–0.055 vs 0.007–0.011 on validation): the summer flights
  are later than the training months.
- Training: best epoch 2–4 for the first text / radar models, 1 for EfficientNet-B0 and
  ConvNeXt-Tiny (their validation loss rises from the second epoch); the validation loss
  flattens after 1–2 epochs (notebook 05, "Do the training curves look sane?"). Each run took
  22–112 s in total on the GPU (the 12 first runs: 662 s; raw stripped 110 s / 74 s;
  EfficientNet-B0 104 s / 42 s, ConvNeXt-Tiny 76 s / 46 s), peak RAM 6.05–11.38 GB.

**The encoder rule applied** (written in `docs/learning_log.md` before these runs; applied by code
in notebook 05, "Which encoders did the rules choose?"). Differences challenger − default, same
flights, 95 % day-block intervals (1,000 resamples, seed 2026):

| Choice | Window | MAE difference (min) | 95 % interval | ROC-AUC difference | 95 % interval |
|---|---|---|---|---|---|
| small CNN − ResNet18 | summer (92 days) | +0.071 | [+0.008, +0.132] | −0.0128 | [−0.0164, −0.0094] |
| small CNN − ResNet18 | validation (59 days) | +0.030 | [−0.020, +0.086] | −0.0258 | [−0.0388, −0.0144] |
| raw text − decoded sentences (first result, reported) | summer | −0.199 | [−0.273, −0.113] | +0.0133 | [+0.0099, +0.0170] |
| raw text − decoded sentences (first result, reported) | validation | −0.079 | [−0.124, −0.028] | +0.0246 | [+0.0170, +0.0324] |
| **raw stripped − decoded sentences (addendum, decides)** | summer | −0.035 | [−0.094, +0.025] | −0.0022 | [−0.0056, +0.0007] |
| **raw stripped − decoded sentences (addendum, decides)** | validation | −0.019 | [−0.053, +0.017] | +0.0059 | [+0.0012, +0.0108] |
| EfficientNet-B0 − ResNet18 (addendum 2) | summer | +0.431 | [+0.338, +0.529] | −0.0233 | [−0.0270, −0.0198] |
| EfficientNet-B0 − ResNet18 (addendum 2) | validation | +0.107 | [+0.043, +0.170] | −0.0033 | [−0.0101, +0.0035] |
| ConvNeXt-Tiny − ResNet18 (addendum 2) | summer | +0.069 | [+0.010, +0.132] | +0.0007 | [−0.0019, +0.0035] |
| ConvNeXt-Tiny − ResNet18 (addendum 2) | validation | +0.017 | [−0.020, +0.055] | +0.0017 | [−0.0044, +0.0078] |

- **Image encoder: ResNet18 stays.** The summer interval is not below 0 (the small CNN is worse
  by 0.07 min). A caveat of the same kind as for the text: a radar image may also recognise the
  airport from fixed patterns around it (ground clutter, terrain), which look the same every
  day, so part of what an image model learns may be "where", not the weather.
- **Image encoder, addendum 2: ResNet18 still stays.** Two more frozen ImageNet encoders were
  compared with it under the same rule (written before they ran; if several image challengers
  pass, the lowest summer MAE wins). EfficientNet-B0 is worse on both windows (summer +0.431
  min, validation +0.107: harm); ConvNeXt-Tiny ranks the flights as well as ResNet18 (ROC-AUC
  differences within luck on both windows) but misses by slightly more minutes in summer
  (+0.069 [+0.010, +0.132]). None of the three image challengers (small CNN, EfficientNet-B0,
  ConvNeXt-Tiny) passes, so the risk of a challenger passing by luck did not arise.
- Text, first result: raw text beat the decoded sentence (summer interval entirely below 0).
  Because raw text also carries the station id and the report times, an **addendum** to the rule
  was written before the next check (`docs/learning_log.md`, 2026-11-30): the text used in the
  fusion is decided between the decoded sentence and the raw text without station id and times
  ("raw stripped"), same two conditions.
- **Text form (addendum): the decoded sentence stays.** Raw stripped − decoded on the summer
  window is −0.035 min, interval [−0.094, +0.025]: not entirely below 0.

Reported, not used to decide (the references also see the report age, the TAF kind and radar
sides with only 1–2 frames):

| Difference | Summer MAE (interval) | Summer ROC-AUC | Validation MAE (interval) | Validation ROC-AUC |
|---|---|---|---|---|
| decoded text − parsed numbers | −0.078 [−0.126, −0.024] | +0.0110 | −0.009 [−0.050, +0.030] | +0.0077 |
| raw text − parsed numbers | −0.277 [−0.355, −0.195] | +0.0243 | −0.088 [−0.147, −0.031] | +0.0323 |
| raw stripped − parsed numbers | −0.113 [−0.165, −0.060] | +0.0088 | −0.029 [−0.089, +0.026] | +0.0136 |
| ResNet18 − radar numbers | −0.116 [−0.188, −0.045] | +0.0271 | −0.048 [−0.127, +0.016] | +0.0408 |
| small CNN − radar numbers | −0.045 [−0.106, +0.018] | +0.0143 | −0.018 [−0.052, +0.013] | +0.0150 |

**Why the addendum: where and when, not weather.** Every raw METAR starts with the station id and
its day / time group (`KCVG 062006Z …`), and the raw TAF groups carry their times (`FM222100`,
`0903/0907`). The decoded sentence has neither, and its METAR part has no wind direction,
pressure, dew point or remarks (except the thunderstorm hint). So the raw text also tells the
network which airports the flight connects and roughly what time it is, which the tabular inputs
already carry. Two pieces of evidence:

- A lookup with **no weather at all** does as well as the raw text on validation: the training
  late rate and median delay per origin + destination + local hour, smoothed toward the overall
  values with 50 pseudo-flights ((n × group value + 50 × overall) / (n + 50); fitted on the
  training rows, `report_phase3.no_weather_lookup_table`, read-only):

  | Validation (333,366 flights) | MAE (min) | ROC-AUC | PR-AUC | Groups in training |
  |---|---|---|---|---|
  | Constant | 18.42 | 0.500 | 0.214 | 1 |
  | No-weather lookup: origin + local hour | 18.34 | 0.6008 | 0.271 | 205 |
  | No-weather lookup: origin + destination + local hour | **18.18** | **0.6174** | 0.290 | 16,813 (99.2 % of the validation flights in a training group) |
  | Text: raw (for comparison) | 18.20 | 0.6180 | 0.312 | – |
  | Text: raw stripped | 18.26 | 0.5993 | 0.299 | – |
  | Text: decoded sentences | 18.28 | 0.5934 | 0.293 | – |

- **Stripping only the station id and the times takes away most of the raw text's lead:** raw −
  raw stripped is −0.164 min [−0.217, −0.102] on the summer window and −0.060 [−0.096, −0.020]
  on validation, i.e. about 80 % of the raw − decoded difference (−0.199 / −0.079). What is left
  (raw stripped − decoded −0.035 / −0.019) is within day-to-day luck.

Raw stripped = the raw METAR without its station id and DDHHMMZ group (a leading METAR / SPECI
word is kept), the raw TAF with `FMddhhmm` → `FM` and every `DDHH/DDHH` group dropped (TEMPO,
PROB30 … kept); everything else stays, remarks included (`weather_text.raw_stripped`, same frozen
MiniLM, new cache: 1,947,425 distinct METAR texts in 299 s, 491,004 TAF texts in 42 s). After
stripping, 0 % of the texts start with a station and time, and 0.001 % of the METARs keep a second
time group (odd concatenated reports). **Remarks can still hold a time:** `PK WND 28045/1948`
(peak wind at 19:48) in 7.2 % of the METAR units, begin / end codes such as `RAB46` (rain began
at :46) in about 5 %, `WSHFT 1930` in 0.6 %; station habits in the remarks (e.g. `AO2`, `$`) can
also hint at the station. The first raw-vs-decoded result stays reported as it is; whether text
adds anything next to the tabular inputs is the Phase 4 ablation.

### 16. Rotation (step 3.4)

**The sequences** (`python -m src.models.rotation`, 616 s): `sql/phase3/rotation_legs.sql` runs on
the output of `sql/gold/legs.sql` itself (same schedule rules and 4 h threshold, Silver flights of
M-1, M, M+1 with Gold's row order); Gold is not rebuilt. For every label_ok flight: the earlier
legs of its current chain (never across a broken link), at most the last 8, oldest first, each
with only what is known at `T_pred` (status, departure delay if it left, arrival delay if it
arrived, known minimum delay, scheduled ground time before the next leg, scheduled duration,
hours between its scheduled departure and `T_pred`, origin, destination) and the moment each
value became known. For 2026-02 the March file (a test month) is never opened: it only holds
later legs, and the parity holds. File: 261 MB, one row group per month.

| Check against Gold (every flight) | Training months | Validation months |
|---|---|---|
| label_ok flights | 4,563,583 | 333,366 |
| flights with at least one earlier leg | 3,480,067 (76.3 %) | 245,696 (73.7 %) |
| legs | 9,227,924 | 597,344 |
| flights with more than 8 earlier legs (capped) | 39,334 (0.86 %) | 1,304 (0.39 %) |
| newest earlier leg ≠ Gold's previous leg (key, status, departure / arrival / known minimum delay, buffer) | 0 | 0 |
| length ≠ min(`x_chain_leg_number` − 1, 8); legs when `x_has_prev` is False | 0; 0 | 0; 0 |
| largest known delay ≠ `x_chain_max_known_delay` (flights with ≤ 8 earlier legs) | 0 | 0 |
| values known after `T_pred` | 0 | 0 |

**The models** (validation, same flights; network and training rules of §13). GRU: per leg the 6
numbers (clipped to their training 0.1–99.9 % range, standardised; NULL → 0 + a 0/1 "known"
flag), a status embedding and the origin / destination airports (one embedding table, 340
training airports, unseen = 0); 64 hidden units; its state after the newest leg is one masked
slot of the head. Reference: Gold's `x_has_prev`, `x_buffer_min`, `x_prev_*` and `x_chain_*` (9
inputs) through the same MLP.

| Validation (333,366 flights) | MAE (min) | MAE late flights | Storm-day MAE | ROC-AUC | PR-AUC | ECE | Best epoch / train time |
|---|---|---|---|---|---|---|---|
| Constant | 18.42 | 68.43 | 26.17 | 0.500 | 0.214 | 0.017 | – |
| XGBoost, all 82 inputs | 15.21 | 50.68 | 20.87 | 0.8174 | 0.643 | 0.006 | – |
| Tabular MLP (82 inputs) | 15.13 | 52.09 | 20.78 | 0.8168 | 0.641 | 0.010 | 10 / 235 s |
| Rotation reference (Gold rotation numbers) | 16.22 | 57.42 | 22.86 | 0.7459 | 0.514 | 0.010 | 4 / 32 s |
| **Rotation GRU** (earlier legs of the chain) | **15.94** | 56.90 | 22.46 | **0.7534** | 0.527 | 0.009 | 4 / 78 s |

| Flights with | Flights (late %) | Reference MAE / ROC-AUC | GRU MAE / ROC-AUC | Tabular MLP MAE / ROC-AUC | GRU − reference, MAE (95 % interval) | GRU − reference, ROC-AUC (95 % interval) |
|---|---|---|---|---|---|---|
| 0 earlier legs | 87,670 (27.3 %) | 28.48 / 0.4996 | 28.48 / 0.5000 | 26.34 / 0.7771 | −0.000 [−0.001, +0.001] | +0.0004 [+0.0002, +0.0007] |
| 1 earlier leg | 92,015 (16.7 %) | 11.52 / 0.7464 | 11.42 / 0.7529 | 10.97 / 0.7968 | −0.101 [−0.123, −0.076] | +0.0065 [+0.0038, +0.0093] |
| 2 or more | 153,681 (20.8 %) | 12.04 / 0.7913 | 11.48 / 0.8037 | 11.22 / 0.8328 | −0.561 [−0.613, −0.509] | +0.0124 [+0.0097, +0.0150] |
| all | 333,366 (21.4 %) | 16.22 / 0.7459 | 15.94 / 0.7534 | 15.13 / 0.8168 | −0.286 [−0.312, −0.261] | +0.0076 [+0.0061, +0.0090] |

- GRU − reference is reported, not a decision (day-block bootstrap, 59 days, 1,000 resamples).
- The sequence adds something where it holds more than the previous leg: on flights with 2 or
  more earlier legs the GRU misses by 0.56 min less than the previous-leg and chain numbers. With
  one earlier leg it sees the same leg as the reference plus its airports, duration and
  scheduled time (−0.10 min). Without an earlier leg (26.3 % of the validation flights, 27.3 %
  late) both rotation models know nothing; the tabular inputs (airline, hour, network state …)
  still rank those flights at 0.78.
- Rotation alone is the strongest single modality after the tabular inputs (weather alone: 18.20
  min at best, §15) but stays below the tabular MLP, also on the flights with 2 or more earlier
  legs (11.48 vs 11.22 min). Whether the sequence adds anything next to the tabular inputs is the
  Phase 4 ablation.
- The GRU cannot tell a broken link from "no previous leg" (both are an empty sequence); the
  reference can (`x_prev_status`). "No previous leg" is rare (3,319 training flights).
- MLflow runs `6f4c3fb761554bc4813121b357f9f867` (GRU, peak 11.9 GB, 152 s in total) and
  `c40581ffc00a434a863c8d5ba0a79080` (reference, 48 s). The per-flight 128-number embeddings of
  the GRU (`embeddings_train.parquet` 499 MB, `embeddings_validation.parquet` 35 MB) were saved
  but never used: the fusion trains this part again.

---

## Phase 4 · Fusion (validation; parts 1–2 of 4)

### 17. Which fusion architecture?

**Main result.** One network with all four modalities reaches a validation MAE of 15.04–15.08
min and a ROC-AUC of about 0.818. By the rule written before the runs, **cross-attention
replaces late fusion** (seed 2026: MAE 15.049, ROC-AUC 0.8182, next-leg MAE 16.164), but
narrowly: its gain over late fusion (0.029 min) is smaller than late fusion's seed-to-seed
spread (0.033 min). Because a whole source is hidden during training, the chosen model copes
with a radar outage: with all radar hidden on every validation flight, its MAE does not get
worse (15.049 → 15.037).

**How it was trained** (`src/models/fusion.py`, docs/project_plan.md §23). Same 4,563,583
training flights and 333,366 validation flights as before. The tabular network (the 82 inputs)
and the rotation GRU are trained together with the fusion head; their saved Phase 3 embeddings
are not used. Text (origin / destination METAR and TAF, decoded sentences, frozen MiniLM) and
radar (origin / destination, frozen ResNet18) are frozen embeddings with a small trainable
projection; a missing slot is masked. Three heads: minutes (L1), late ≥ 15 min (BCE), next-leg
minutes (L1, only on flights with a next-leg label: 66 % of training flights, 211,134
validation flights). Early stopping on the validation loss. MLflow experiment `phase4_fusion`;
results in `results_dir/p4_<arch>_s<seed>_v2/`.

**Hiding a whole source (modality dropout, training only).** Each source is hidden for 15 % of
the flights, on its own draw, both sides at once: the radar block = the 2 radar slots + every
tabular radar input (`x_o_radar_*`, `x_d_radar_*`: 10 inputs, 18 encoded columns); the text
block = the 4 text slots + every tabular METAR and TAF input (92 encoded columns). A hidden input
takes exactly the value Gold writes for a missing source, read on the label_ok rows of the
training and validation months: radar → 0 frames and NULL shares, max dBZ and trend (121,903
destination and 1,068 origin rows); METAR → `metar_ok` False and every other METAR column NULL
(1,762 destination rows); TAF → `taf_covered` False and every other TAF column NULL, the kind
included (22,336 destination rows); the origin METAR and TAF are never missing there and follow
the same rule. These values are encoded by the run's own fitted preprocessing (missing flags 1,
training fills). Checked: the validation flights whose destination radar (9,217), METAR (114)
or TAF (1,466) is really missing carry exactly the encoded values the dropout writes; hand-made
tests prove that a hidden flight equals a real flight with that source missing and that only
that source's inputs change. A first version hid the slots only (runs `p4_<arch>_s<seed>`,
kept, tagged `superseded` in MLflow); it is compared below.

**The rule** (`docs/learning_log.md`, written before any fusion run): late fusion is the default;
cross-attention or gated replaces it only if the 95 % day-block interval of MAE(challenger) −
MAE(late fusion) on validation is entirely below 0; seed 2026 decides.

Every run, validation:

| Architecture | Seed | MAE (min) | ROC-AUC | PR-AUC | Next-leg MAE |
|---|---|---|---|---|---|
| Late fusion | 2026 | 15.079 | 0.8183 | 0.6460 | 16.159 |
| Late fusion | 2027 | 15.048 | 0.8179 | 0.6465 | 16.135 |
| Late fusion | 2028 | 15.081 | 0.8178 | 0.6451 | 16.161 |
| Cross-attention | 2026 | 15.049 | 0.8182 | 0.6459 | 16.164 |
| Cross-attention | 2027 | 15.036 | 0.8178 | 0.6463 | 16.150 |
| Cross-attention | 2028 | 15.054 | 0.8178 | 0.6461 | 16.148 |
| Gated | 2026 | 15.071 | 0.8178 | 0.6454 | 16.161 |
| Gated | 2027 | 15.039 | 0.8186 | 0.6473 | 16.123 |
| Gated | 2028 | 15.048 | 0.8185 | 0.6463 | 16.141 |

All nine runs are within 0.05 min of each other. Cross-attention has the lowest MAE at seeds
2026 and 2027, gated at seed 2028.

Spread over the three seeds (largest − smallest):

| Architecture | Mean MAE | MAE spread | ROC-AUC spread | Next-leg MAE spread |
|---|---|---|---|---|
| Late fusion | 15.069 | 0.033 | 0.0005 | 0.026 |
| Cross-attention | 15.046 | 0.018 | 0.0004 | 0.016 |
| Gated | 15.053 | 0.032 | 0.0008 | 0.038 |

The rule applied (seed 2026, same flights, 59 days resampled 1,000 times):

| Difference | MAE (min) | 95 % interval | ROC-AUC | 95 % interval |
|---|---|---|---|---|
| Cross-attention − late fusion | −0.029 | [−0.056, −0.001] | −0.0001 | [−0.0006, +0.0004] |
| Gated − late fusion | −0.008 | [−0.029, +0.012] | −0.0005 | [−0.0010, −0.0000] |

- **Cross-attention replaces late fusion:** its MAE interval is entirely below 0; gated's is
  not.
- The margin is thin. The interval stops just short of 0 (−0.001), and the gain (0.029 min,
  under 2 seconds per flight) is smaller than the seed spread of late fusion (0.033 min). At
  seed 2026 late fusion had its weakest run (15.079; 15.048 at seed 2027). Reported, not part
  of the rule: at seeds 2027 and 2028, cross-attention − late fusion is −0.012 [−0.044, +0.018]
  and −0.027 [−0.067, +0.004], gated − late fusion −0.009 [−0.023, +0.006] and −0.033 [−0.071,
  +0.000] (upper end +0.00002): every interval contains 0, every difference is negative.
- Cost: cross-attention trains in 14–23 min per run, late fusion in about 5, gated in 5–8.
  Part 2 trains its 15 modality combinations with the chosen architecture.

**Did hiding the whole source change the result?** Means over the three seeds, first version
(slots only) vs whole source:

| Mean of 3 seeds | MAE old | MAE new | ROC-AUC old | ROC-AUC new | Next-leg old | Next-leg new |
|---|---|---|---|---|---|---|
| Late fusion | 15.081 | 15.069 | 0.8173 | 0.8180 | 16.144 | 16.152 |
| Cross-attention | 15.065 | 15.046 | 0.8177 | 0.8179 | 16.166 | 16.154 |
| Gated | 15.068 | 15.053 | 0.8172 | 0.8183 | 16.152 | 16.142 |

| Rule at seed 2026 | Cross-attention − late | Gated − late | Decision |
|---|---|---|---|
| Slots-only dropout (first version) | −0.005 [−0.024, +0.012] | −0.007 [−0.027, +0.014] | late fusion |
| Whole-source dropout | −0.029 [−0.056, −0.001] | −0.008 [−0.029, +0.012] | **cross-attention** |

The whole-source dropout lowered the MAE of every architecture a little (0.012–0.019 min on
average), moved the ROC-AUC by at most 0.001, and changed the decision.

**How does the chosen model cope with a radar outage?** The chosen model scored again on the
validation flights with all radar hidden on every flight (both images masked, every radar input
at its Gold missing value, as during the April 2026 radar gap of the test months; `python -m
src.models.fusion --outage-of <run> --hide radar`; nothing retrained, the normal scores
reproduce the saved predictions exactly). The same architecture trained with the first dropout
is shown for comparison:

| Cross-attention, seed 2026 | MAE (min) | ROC-AUC | PR-AUC | Storm-day MAE | Next-leg MAE |
|---|---|---|---|---|---|
| Whole-source dropout, as trained | 15.049 | 0.8182 | 0.6459 | 20.909 | 16.164 |
| Whole-source dropout, radar hidden | 15.037 | 0.8179 | 0.6464 | 20.211 | 16.104 |
| Slots-only dropout, as trained | 15.072 | 0.8180 | 0.6453 | 21.193 | 16.175 |
| Slots-only dropout, radar hidden | 15.180 | 0.8121 | 0.6402 | 20.546 | 16.302 |

- With the whole-source dropout a full radar outage costs nothing (MAE −0.012 min, ROC-AUC
  −0.0003). Trained with the first dropout, the same architecture loses 0.109 min and 0.0059 of
  ROC-AUC: in training it almost never saw the radar inputs missing (origin radar numbers for
  about 0.2 % of flights).
- In both models, hiding radar lowers the storm-day MAE by about 0.7 min: on the few winter
  thunderstorm days (5,940 validation flights) the radar inputs do not seem to help. Part 2
  measures what radar adds by removing the modality.

For context (same flights; whether a fusion model replaces XGBoost is part 2 of the rule):

| Validation | MAE (min) | ROC-AUC | PR-AUC | Next-leg MAE |
|---|---|---|---|---|
| Constant | 18.424 | 0.500 | 0.214 | 17.817 |
| XGBoost (Phase 2) | 15.209 | 0.8174 | 0.6426 | 16.304 |
| Tabular MLP (Phase 3) | 15.128 | 0.8168 | 0.6412 | – |
| Rotation GRU (Phase 3) | 15.936 | 0.7534 | 0.5267 | – |
| Cross-attention fusion, seed 2026 | 15.049 | 0.8182 | 0.6459 | 16.164 |

- The chosen fusion is 0.08 min below the tabular network alone and 0.16 below XGBoost, with the
  same ranking quality as XGBoost; its next-leg MAE is 0.14 min below XGBoost's next-leg model.
  No interval was computed for these gaps here: part 2 does it.
- Like the tabular network, the fusion misses the late flights by more than XGBoost: MAE on
  flights ≥ 15 min late 51.91 (XGBoost 50.68). Storm-day MAE 20.91 (XGBoost 20.87), ECE 0.013
  (0.006), best F1 0.583 (0.584), cost per 1,000 flights 95.7 (95.6).

How much the gated fusion uses each modality (average weight; weights add up to 1 per flight):

| Seed | Tabular | Rotation (when present) | Text | Radar |
|---|---|---|---|---|
| 2026 | 0.553 | 0.357 (0.484) | 0.048 | 0.043 |
| 2027 | 0.429 | 0.361 (0.489) | 0.109 | 0.102 |
| 2028 | 0.454 | 0.360 (0.489) | 0.087 | 0.099 |

The gate leans on the tabular inputs and the aircraft's earlier legs; text and radar get small
weights. A weight is how much the gate mixes in a modality, not how much accuracy it adds.

**Training and checks**
- Best epoch 4–10 of 7–13; no run jumps to a suspiciously good score (notebook 06 §1).
- Network size: late fusion 927,095 parameters, cross-attention 962,423, gated 797,835.
- Data preparation ≈ 110–160 s per run; peak RAM 7.9–8.3 GB, GPU 2.8–3.4 GB (RTX 3050 6 GB).
  The embedding tables stay one row per unit on the GPU (2.4 GB); a per-flight copy of the 6
  slots would take about 25 GB.
- The fusion's arrays are identical to the Phase 3 code's: slot rows and rotation sequences
  checked on train 2025-12 + validation; the month-by-month reads equal one read; the streamed
  ResNet18 table equals the cache.
- GPU training is not bit-reproducible: the first-version late fusion at seed 2026, run twice
  with the same code and seed, gave MAE 15.083 then 15.077.
- MLflow runs (seed 2026): late `3c26122c…`, cross-attention `cc066d01…`, gated `e8d78fff…`;
  outage checks `p4_cross_attention_s2026_v2_outage_radar` and
  `p4_cross_attention_s2026_outage_radar` (same names in `results_dir`).

### 18. Which modalities matter, and which model goes to production?

**Main result.** With the chosen architecture (cross-attention), the tabular inputs and the
aircraft's earlier legs carry the prediction: tabular + rotation alone (validation MAE 15.033
min, mean of 3 seeds) is level with all four modalities (15.046), and removing the earlier
legs costs 0.127 min. In winter the weather texts and radar images add nothing measurable (the
radar images even cost 0.020 min); the parsed METAR / TAF numbers add about 0.03 min. By the
rule written before the runs, **the equal-weight average of XGBoost and the fusion becomes the
production model**: MAE 15.009 vs 15.209 min (difference −0.200, 95 % interval [−0.220,
−0.179]), ROC-AUC 0.8204 vs 0.8174. Every model the test will score is frozen in
`results_dir/phase4_freeze.json`.

**How it was run.** `python -m src.models.ablation` trained 54 fusion runs one at a time (each
in its own process; seed 2026 for every configuration, then 2027, then 2028; resumable), all
with the architecture and dropout of §17 on the same training and validation flights; the 3
all-modality runs of §17 were reused. 19 configurations:
- the 15 non-empty combinations of tabular, rotation, text and radar. **Leaving out text or
  radar removes their slots only:** the parsed METAR / TAF and radar numbers stay among the
  tabular inputs. "Text only" and "radar only" have no tabular input at all;
- three **whole-source removals** (`--drop-source`): no radar source (no radar slot and none of
  the 10 radar inputs), no text source (no text slot and none of the 48 METAR / TAF inputs), no
  weather source (tabular without any of the 58 weather inputs, + rotation);
- all modalities **without the destination weather** (30 inputs and 3 slots removed).

They are reported, never used to choose. A difference to the full fusion is called
**meaningful** only if its 95 % day-block interval (seed 2026, 1,000 resamples of the 59 days)
excludes 0 **and** it is larger than the seed spread, the larger of the two models' MAE ranges
over the three seeds.

Every configuration, validation, seed 2026 (delay, ranking, calibration, next leg):

| Validation, seed 2026 | MAE (min) | Storm-day MAE | ROC-AUC | ECE | Next-leg MAE |
|---|---|---|---|---|---|
| Naive upstream (rule) | 19.572 | 26.59 | 0.7059 | – | – |
| XGBoost (Phase 2) | 15.209 | 20.87 | 0.8174 | 0.0060 | 16.304 |
| Fusion: all modalities | 15.049 | 20.91 | 0.8182 | 0.0132 | 16.164 |
| Without text slots | 15.052 | 20.93 | 0.8181 | 0.0141 | 16.167 |
| Without radar slots | 15.029 | 20.41 | 0.8185 | 0.0130 | 16.087 |
| No destination weather | 15.079 | 21.09 | 0.8155 | 0.0126 | 16.236 |
| Without rotation | 15.177 | 20.83 | 0.8162 | 0.0143 | 16.226 |
| Tabular only | 15.160 | 20.86 | 0.8155 | 0.0104 | 16.192 |
| Radar source removed | 15.037 | 20.37 | 0.8179 | 0.0109 | 16.090 |
| Text source removed | 15.084 | 20.73 | 0.8153 | 0.0146 | 16.289 |
| No weather source | 15.098 | 20.58 | 0.8120 | 0.0107 | 16.334 |
| Without tabular | 15.817 | 22.08 | 0.7802 | 0.0108 | 16.684 |
| Tabular + rotation | 15.032 | 20.46 | 0.8170 | 0.0140 | 16.122 |
| Tabular + text | 15.159 | 20.66 | 0.8160 | 0.0126 | 16.169 |
| Tabular + radar | 15.173 | 21.14 | 0.8157 | 0.0128 | 16.238 |
| Rotation + text | 15.791 | 21.83 | 0.7768 | 0.0177 | 16.644 |
| Rotation + radar | 15.951 | 22.61 | 0.7726 | 0.0148 | 16.914 |
| Rotation only | 15.931 | 22.45 | 0.7542 | 0.0106 | 16.894 |
| Text + radar | 18.266 | 25.15 | 0.5935 | 0.0092 | 17.618 |
| Text only | 18.280 | 25.36 | 0.5931 | 0.0110 | 17.594 |
| Radar only | 18.391 | 26.32 | 0.5692 | 0.0124 | 17.826 |

Alerts (thresholds chosen on validation: best F1 for precision / recall, cheapest cost for the
cost per 1,000 flights; per configuration in notebook 06 §2):

| Validation, seed 2026 | Threshold | Precision | Recall | F1 | Cost / 1,000 |
|---|---|---|---|---|---|
| Naive upstream (rule) | 0 min | 0.315 | 0.779 | 0.448 | 119.8 |
| XGBoost (Phase 2) | 0.301 | 0.575 | 0.592 | 0.584 | 95.6 |
| Fusion: all modalities | 0.286 | 0.573 | 0.593 | 0.583 | 95.7 |
| The other 11 configurations with tabular inputs | 0.240–0.291 | 0.544–0.570 | 0.593–0.629 | 0.579–0.584 | 95.5–98.0 |
| Without tabular, with rotation (4) | 0.223–0.282 | 0.375–0.479 | 0.564–0.692 | 0.486–0.526 | 107.8–112.5 |
| Weather only (3) | 0.174–0.181 | 0.229–0.241 | 0.746–0.830 | 0.360–0.366 | 152.6–154.8 |

Over the three seeds (range = largest − smallest MAE):

| Fusion configuration | MAE mean | MAE range | ROC-AUC mean | Next-leg mean |
|---|---|---|---|---|
| All modalities | 15.046 | 0.018 | 0.8179 | 16.154 |
| Without text slots | 15.057 | 0.019 | 0.8175 | 16.186 |
| Without radar slots | 15.036 | 0.012 | 0.8181 | 16.102 |
| No destination weather | 15.066 | 0.036 | 0.8157 | 16.239 |
| Without rotation | 15.176 | 0.042 | 0.8163 | 16.207 |
| Tabular only | 15.157 | 0.015 | 0.8158 | 16.185 |
| Radar source removed | 15.042 | 0.032 | 0.8183 | 16.101 |
| Text source removed | 15.088 | 0.023 | 0.8152 | 16.280 |
| No weather source | 15.092 | 0.017 | 0.8119 | 16.336 |
| Without tabular | 15.803 | 0.029 | 0.7819 | 16.704 |
| Tabular + rotation | 15.033 | 0.016 | 0.8175 | 16.127 |
| Tabular + text | 15.161 | 0.007 | 0.8165 | 16.163 |
| Tabular + radar | 15.187 | 0.035 | 0.8157 | 16.253 |
| Rotation + text | 15.774 | 0.033 | 0.7773 | 16.619 |
| Rotation + radar | 15.918 | 0.057 | 0.7738 | 16.903 |
| Rotation only | 15.941 | 0.019 | 0.7542 | 16.903 |
| Text + radar | 18.297 | 0.073 | 0.5922 | 17.627 |
| Text only | 18.279 | 0.004 | 0.5930 | 17.609 |
| Radar only | 18.390 | 0.037 | 0.5683 | 17.814 |

Each configuration minus the full fusion (seed 2026, same flights):

| Minus the full fusion | MAE diff | 95 % interval | Seed spread | Meaningful | ROC-AUC diff |
|---|---|---|---|---|---|
| Without text slots | +0.003 | [−0.017, +0.024] | 0.019 | no | −0.0001 |
| Without radar slots | −0.020 | [−0.046, −0.001] | 0.018 | **yes** (better) | +0.0003 |
| No destination weather | +0.030 | [+0.007, +0.050] | 0.036 | no | −0.0027 |
| Without rotation | +0.127 | [+0.095, +0.159] | 0.042 | **yes** | −0.0020 |
| Tabular only | +0.111 | [+0.080, +0.139] | 0.018 | **yes** | −0.0027 |
| Radar source removed | −0.012 | [−0.038, +0.011] | 0.032 | no | −0.0003 |
| Text source removed | +0.034 | [+0.004, +0.066] | 0.023 | **yes** | −0.0029 |
| No weather source | +0.049 | [+0.008, +0.089] | 0.018 | **yes** | −0.0062 |
| Tabular + rotation | −0.017 | [−0.059, +0.017] | 0.018 | no | −0.0012 |
| Tabular + text | +0.109 | [+0.079, +0.139] | 0.018 | **yes** | −0.0022 |
| Tabular + radar | +0.123 | [+0.093, +0.155] | 0.035 | **yes** | −0.0025 |
| Without tabular (4 configurations with rotation) | +0.742 to +0.901 | all above 0 | 0.019–0.057 | **yes** | −0.038 to −0.064 |
| Weather only (3 configurations) | +3.216 to +3.342 | all above 0 | 0.018–0.073 | **yes** | −0.225 to −0.249 |

- **The aircraft's earlier legs matter most after the tabular inputs:** without rotation +0.127
  min, tabular only +0.111; tabular + rotation is level with the full fusion.
- **The weather numbers help a little; the weather texts do not.** Removing the text source
  (texts and METAR / TAF numbers) costs 0.034 min, removing all weather 0.049 min and 0.006 of
  ROC-AUC; removing only the text slots changes nothing (+0.003).
- **The radar images hurt slightly in winter:** without the radar slots the MAE falls by 0.020
  min, just beyond the noise (seed spread 0.018, interval up to −0.001). Removing the whole
  radar source (−0.012) is within the noise.
- The destination weather adds 0.030 min, less than the seed spread (0.036): not meaningful.
- Validation is winter (origin TAF thunderstorm in 0.3–0.4 % of its rows); the test months are
  March–August, so the same comparison there may give weather a larger role.

**Storm days** (thunderstorm at the origin that day): 5,940 validation flights on only 7 days
(8 hub-days), 32.4 % late (all validation 21.4 %), mean delay 21.6 min, median 1 min. Seed
2026; the intervals resample the 7 storm days:

| Storm days, seed 2026 | Storm-day MAE | Storm-day ROC-AUC | Mean prediction (min) | MAE diff vs all | 95 % interval |
|---|---|---|---|---|---|
| All modalities | 20.91 | 0.8178 | 12.43 | – | – |
| Without radar slots | 20.41 | 0.8204 | 11.85 | −0.499 | [−1.230, +0.018] |
| Radar source removed | 20.37 | 0.8166 | 10.96 | −0.537 | [−1.468, +0.127] |
| Without text slots | 20.93 | 0.8175 | 12.61 | +0.022 | [−0.106, +0.145] |
| Text source removed | 20.73 | 0.8124 | 11.20 | −0.178 | [−0.726, +0.149] |
| No weather source | 20.58 | 0.7942 | 7.74 | −0.330 | [−1.274, +0.342] |

- Radar raises the storm-day predictions (12.43 min with all modalities, 10.96 without the radar
  source) without ranking storm-day flights better (ROC-AUC 0.8178 vs 0.8204 without the radar
  slots and 0.8166 without the radar source), as the outage check of §17 suggested. The
  storm-day MAE is about 0.5 min lower without radar, but with 7 days every interval contains 0.
- The weather numbers do help the storm-day ranking: with no weather source the storm-day
  ROC-AUC falls to 0.7942 (−0.024) and the mean prediction to 7.74 min.

**Which model goes to production?** The production part of the fusion rule (written before
any fusion run): XGBoost (`main_2024_2025`) stays unless a challenger's 95 % day-block interval
of MAE(challenger) − MAE(XGBoost) on validation is entirely below 0; several passing → the
lowest validation MAE. Three challengers:
- the chosen fusion (`p4_cross_attention_s2026_v2`);
- XGBoost + compressed embeddings (`python -m src.models.xgb_embeddings` →
  `p4_xgb_embeddings`): one PCA per embedding table (METAR and TAF decoded sentences, MiniLM;
  radar, ResNet18), fitted on the distinct units of training flights only (METAR 1,808,834,
  TAF 1,092,193, radar 1,649,285 units), 16 components (fixed in advance; they keep 89.5 % /
  80.5 % / 79.2 % of the variance), applied to the 6 slots = 96 inputs next to the 82; a missing
  slot = empty values. Same settings as `main_2024_2025` (minutes B10, chance C8, next leg B10),
  early stopping on validation, every training row (matrix given to XGBoost in chunks);
- the equal-weight average of XGBoost and the fusion (`python -m src.models.production average`
  → `p4_average_xgb_cross_attention_s2026_v2`): minutes, chance and next leg, weights 0.5 / 0.5.

| Validation | MAE (min) | ROC-AUC | Next-leg MAE | Storm-day MAE | ECE | Cost / 1,000 |
|---|---|---|---|---|---|---|
| XGBoost (Phase 2) | 15.209 | 0.8174 | 16.304 | 20.87 | 0.0060 | 95.6 |
| Fusion (cross-attention, seed 2026) | 15.049 | 0.8182 | 16.164 | 20.91 | 0.0132 | 95.7 |
| XGBoost + compressed embeddings | 15.234 | 0.8166 | 16.345 | 21.09 | 0.0066 | 95.9 |
| **Average of XGBoost and the fusion** | **15.009** | **0.8204** | **16.100** | **20.62** | 0.0072 | **94.8** |

| Challenger − XGBoost | MAE (min) | 95 % interval | ROC-AUC | 95 % interval |
|---|---|---|---|---|
| Fusion (cross-attention, seed 2026) | −0.160 | [−0.199, −0.115] | +0.0008 | [−0.0003, +0.0017] |
| XGBoost + compressed embeddings | +0.024 | [+0.013, +0.035] | −0.0008 | [−0.0014, −0.0003] |
| Average of XGBoost and the fusion | −0.200 | [−0.220, −0.179] | +0.0030 | [+0.0024, +0.0035] |

- **The average becomes the production model:** the fusion and the average pass, and the
  average has the lower MAE (15.009 min). It is also the only challenger that ranks flights
  better than XGBoost beyond luck (ROC-AUC +0.0030). The gain is small: 0.2 min per flight
  (1.3 % of XGBoost's MAE).
- The compressed embeddings make XGBoost slightly worse on every column, although its trees put
  4–11 % of their split gain on them (minutes 3.8 %, chance 8.5 %, next leg 10.7 %): used, but
  not in a way that carries over to new days.
- Cost: the XGBoost + embeddings training peaked at 16.0 GB of working set (the depth-10
  histograms grow with the number of inputs; Windows paged other programs out), 23 min in all.

**The freeze** (`python -m src.models.production freeze`, then `verify`):
`results_dir/phase4_freeze.json` lists 81 models with the SHA-256 of their 315 files (306 MB):
the 4 Phase 2 models (constant, the two naive rules, XGBoost), the 12 Phase 3 validation models,
XGBoost + compressed embeddings, the average, and the 63 version-2 fusion runs (3
architectures × 3 seeds, 19 part-2 configurations × 3 seeds). Each entry holds its thresholds
chosen on validation (best F1, cheapest cost), its ECE and short settings; the production model
is the average (it needs XGBoost and `p4_cross_attention_s2026_v2`). The manifest also hashes
the frozen encoder weights (MiniLM, ResNet18, EfficientNet-B0, ConvNeXt-Tiny, the small CNN, the
radar scale) and the code, and records the fusion rule. Summer-window runs and the superseded
first-version fusion runs are not listed; every listed run was scored on the validation months
only (checked). The test months were not opened.

**Training and checks**
- 54 fusion runs in 13.9 h (4.8–24.7 min each: from 4.8 min for radar only to 24.7 min for
  rotation + text), peak RAM 3.0–8.1 GB, GPU 0.4–3.4 GB; no run failed. The whole-source removals
  prepared the expected inputs (72 tabular inputs without the radar source, 34 without the text
  source, 24 without any weather, no slot in the last one).
- MLflow experiment `phase4_fusion` (seed 2026, e.g. tabular + rotation `45053309…`, radar
  source removed `f2c7b20e…`); XGBoost + embeddings `c2f429c8…`; the average `50b59b57…`.
- The "seed spread" of a difference is the larger of the two models' MAE ranges over the three
  seeds, as the addendum to the fusion rule in `docs/learning_log.md` defines it.

---

## Phase 4 · The test months (parts 3–4 of 4, opened once)

### 19. How do the frozen models score on the test months?

**Main result.** The choices made on winter validation hold in summer. The production model, the
equal-weight average of XGBoost and the cross-attention fusion, reaches a test MAE of 17.263
min against 17.563 for XGBoost (difference −0.300, 95 % day-block interval [−0.313, −0.288]),
ranks late flights better (ROC-AUC 0.8450 vs 0.8422), predicts the next leg better (20.047 vs
20.333) and is the best calibrated model (ECE 0.0037). It does not lower the MAE of the fusion
alone (+0.003, within the noise). The tabular inputs and the aircraft's earlier legs still carry
the prediction, but in summer the parsed weather numbers matter about four times more than in
winter; the weather texts and radar images still add nothing measurable.

**How it was done** (Golden rule 3; docs/project_plan.md §23). Three commands, in an order the code
enforces; nothing was retrained, tuned or chosen on the test months:

```
python -m src.models.test_inputs          # verify the freeze, parity on a validation month, test inputs, verify again
python -m src.models.test_scoring rescore # every frozen model re-scored on validation by the test scoring code
python -m src.models.test_scoring score   # the one-time marker, then every frozen model on the test months
```

- **Test inputs** (`src/models/test_inputs.py`): the units, MiniLM text caches (raw, decoded, raw
  stripped), radar caches (ResNet18, small CNN, EfficientNet-B0, ConvNeXt-Tiny, the frozen radar
  scale) and rotation legs of the test months, built by the unchanged Phase 3 functions into a NEW
  folder (`<phase3_dir>/test_months/`): 473,691 METAR, 290,683 TAF and 432,929 radar units;
  2,370,167 earlier legs of 892,680 flights, 0 mismatches with Gold in every month. Before, the
  same code rebuilt the last validation month: units and rotation legs identical to the frozen
  ones, and every re-encoded text and radar embedding identical to the cached one (largest
  difference 0). The sizes and times of the 217 frozen input files were the same before and
  after; the freeze verified before and after. 1,285 s.
- **Validation re-score** (`src/models/test_scoring.py rescore`): before any test row was read,
  every frozen model went through the new scoring path on validation and was compared with its
  saved validation predictions. **81 of 81 identical to the last bit**, networks included
  (tolerance allowed: 0.001 min, 0.0001 in chance); the frozen thresholds applied to these
  predictions gave back every saved validation precision, recall, F1 and cost exactly. 339 s.
- **Test scoring** (`score`): the one-time marker `results_dir/phase4_test_opened.json` was
  written at 2026-12-01 13:12:03 (freeze 10:52:55, SHA-256 `61f994e9…`), before the first test
  row was read; then each model's test predictions and metrics at its frozen thresholds went to
  `results_dir/<run>/test/` (written once: a finished model is never overwritten) with one MLflow
  run per model tagged `test` (experiment `phase4_test`, 81 runs). 998 s.
- Unseen inputs: 7 destinations never seen in training (CKB, ITO, LNS, LWB, LYH, PAH, SHD: 1,314
  test flights) are missing for XGBoost and the unseen code for the networks; 3,008 of 2,370,167
  earlier legs touch an airport the rotation network never saw.

Test inputs present, per month (o = origin, d = destination; the rest is missing and encoded
like any missing source):

| Test month | Flights | METAR o / d (%) | TAF o / d (%) | Radar o / d (%) | Earlier legs (%) |
|---|---|---|---|---|---|
| 2026-03 | 192,339 | 100.0 / 100.0 | 100.0 / 99.5 | 99.9 / 97.3 | 74.6 |
| 2026-04 | 192,907 | 100.0 / 100.0 | 100.0 / 99.5 | 97.3 / 95.0 | 76.4 |
| 2026-05 | 200,571 | 100.0 / 100.0 | 100.0 / 99.4 | 99.2 / 96.7 | 76.6 |
| 2026-06 | 195,815 | 100.0 / 100.0 | 100.0 / 99.4 | 100.0 / 97.2 | 75.6 |
| 2026-07 | 202,317 | 100.0 / 100.0 | 100.0 / 99.4 | 100.0 / 97.1 | 74.8 |
| 2026-08 | 197,799 | 100.0 / 99.9 | 100.0 / 99.5 | 100.0 / 97.4 | 75.3 |

The April dip in origin radar is the radar gap of 1–2 April 2026 (5,239 flights, below).

**The ablation table of the plan** (docs/project_plan.md §10 step 4.3), test months, fusion at seed
2026 (the deciding seed). Summer delays are longer (26.7 % late, against 21.4 % in validation), so
every MAE is higher than on validation:

| Test months | MAE (min) | Storm-day MAE | ROC-AUC | ECE | Next-leg MAE |
|---|---|---|---|---|---|
| Naive upstream (rule) | 22.480 | 34.23 | 0.7229 | – | – |
| XGBoost (Phase 2) | 17.563 | 26.96 | 0.8422 | 0.0049 | 20.333 |
| Fusion: all modalities | 17.261 | 26.69 | 0.8435 | 0.0092 | 20.085 |
| Fusion: without text slots | 17.261 | 26.67 | 0.8435 | 0.0098 | 20.085 |
| Fusion: text source removed | 17.300 | 26.82 | 0.8420 | 0.0112 | 20.229 |
| Fusion: without radar slots | 17.282 | 26.73 | 0.8433 | 0.0103 | 20.084 |
| Fusion: radar source removed | 17.327 | 26.86 | 0.8425 | 0.0087 | 20.098 |
| Fusion: no destination weather | 17.322 | 26.76 | 0.8411 | 0.0097 | 20.175 |
| Fusion: without rotation | 17.435 | 26.91 | 0.8421 | 0.0103 | 20.157 |
| Fusion: tabular only | 17.454 | 26.94 | 0.8416 | 0.0115 | 20.175 |
| Fusion: no weather source | 17.466 | 27.41 | 0.8362 | 0.0092 | 20.393 |
| **Average of XGBoost and the fusion (production)** | **17.263** | **26.58** | **0.8450** | **0.0037** | **20.047** |

Alerts at the thresholds frozen on validation (best F1 for precision / recall / F1, cheapest cost
for the cost per 1,000 flights):

| Test months, frozen thresholds | Threshold | Precision | Recall | F1 | Cost / 1,000 |
|---|---|---|---|---|---|
| Naive upstream (rule) | 0 min | 0.387 | 0.799 | 0.521 | 121.4 |
| XGBoost (Phase 2) | 0.301 | 0.614 | 0.694 | 0.651 | 95.3 |
| Fusion: all modalities | 0.286 | 0.614 | 0.698 | 0.653 | 94.9 |
| The other 8 fusion rows above | 0.263–0.291 | 0.597–0.607 | 0.698–0.715 | 0.644–0.651 | 95.1–97.9 |
| **Average (production)** | 0.295 | 0.617 | 0.698 | **0.655** | **94.7** |
| No alert / alert on every flight | – | – / 0.267 | 0 / 1 | – | 267.0 / 146.6 |

- Every fusion configuration with the tabular inputs beats XGBoost; the average and the fusion
  are level on MAE, the average ranks, calibrates and predicts the next leg best.
- F1 is higher than on validation, because summer has more late flights: about 0.58 → 0.65 for
  XGBoost, the average and the fusions with the tabular inputs, 0.448 → 0.521 for the naive rule.

**Does the production model beat XGBoost and the fusion?** Reported, not a decision (the 184
test days resampled 1,000 times):

| Test months | MAE (min) | ROC-AUC | Next-leg MAE (min) |
|---|---|---|---|
| Average − XGBoost | −0.300 [−0.313, −0.288] | +0.0029 [+0.0026, +0.0031] | −0.286 [−0.309, −0.265] |
| Average − fusion | +0.003 [−0.013, +0.016] | +0.0016 [+0.0014, +0.0018] | −0.039 [−0.070, −0.009] |
| Fusion − XGBoost | −0.303 [−0.324, −0.280] | +0.0013 [+0.0009, +0.0017] | −0.248 [−0.298, −0.199] |
| XGBoost + embeddings − XGBoost | +0.040 [+0.033, +0.048] | −0.0009 [−0.0011, −0.0006] | +0.036 [+0.023, +0.050] |

- **The average beats XGBoost beyond luck on all three scores**, by more than on validation
  (MAE −0.300 vs −0.200 min: 1.7 % of XGBoost's MAE). It is better on the MAE and the ROC-AUC of
  every month, every hub and both storm and clear days.
- **The average does not lower the MAE of the fusion alone** (+0.003, within the noise); its gain
  over the fusion is ranking and the next leg. Its validation MAE gain over the fusion (−0.040)
  does not hold.
- Compressed embeddings still make XGBoost slightly worse.

**Which modalities matter in summer?** The 19 configurations at seeds 2026–2028 (range = largest
− smallest MAE):

| Fusion configuration | Test MAE mean | Test MAE range | Test ROC-AUC mean | Validation MAE mean |
|---|---|---|---|---|
| All modalities | 17.284 | 0.048 | 0.8434 | 15.046 |
| Tabular + rotation | 17.273 | 0.016 | 0.8431 | 15.033 |
| Without radar slots | 17.278 | 0.010 | 0.8433 | 15.036 |
| Without text slots | 17.279 | 0.028 | 0.8432 | 15.057 |
| Text source removed | 17.309 | 0.022 | 0.8419 | 15.088 |
| Radar source removed | 17.322 | 0.029 | 0.8425 | 15.042 |
| No destination weather | 17.322 | 0.024 | 0.8410 | 15.066 |
| Without rotation | 17.441 | 0.043 | 0.8421 | 15.176 |
| Tabular only | 17.441 | 0.031 | 0.8419 | 15.157 |
| No weather source | 17.457 | 0.024 | 0.8363 | 15.092 |
| Tabular + text / tabular + radar | 17.426 / 17.460 | 0.003 / 0.052 | 0.8421 / 0.8418 | 15.161 / 15.187 |
| Without tabular (4 configurations with rotation) | 18.234–18.830 | 0.015–0.070 | 0.7777–0.8144 | 15.774–15.941 |
| Weather only (3 configurations) | 22.070–22.295 | 0.023–0.034 | 0.6253–0.6562 | 18.279–18.390 |

Each configuration minus the full fusion at seed 2026; meaningful = interval excludes 0 AND larger
than the seed spread (the larger of the two models' ranges, written before the test was opened):

| Minus the full fusion (test) | MAE diff | 95 % interval | Seed spread | Meaningful | ROC-AUC diff |
|---|---|---|---|---|---|
| Without text slots | +0.000 | [−0.014, +0.015] | 0.048 | no | +0.0001 |
| Without radar slots | +0.021 | [+0.004, +0.036] | 0.048 | no | −0.0002 |
| No destination weather | +0.061 | [+0.041, +0.082] | 0.048 | **yes** | −0.0024 |
| Without rotation | +0.174 | [+0.155, +0.195] | 0.048 | **yes** | −0.0013 |
| Tabular only | +0.193 | [+0.171, +0.216] | 0.048 | **yes** | −0.0018 |
| Radar source removed | +0.066 | [+0.043, +0.091] | 0.048 | **yes** | −0.0009 |
| Text source removed | +0.039 | [+0.016, +0.064] | 0.048 | no | −0.0015 |
| No weather source | +0.205 | [+0.165, +0.248] | 0.048 | **yes** | −0.0072 |
| Tabular + rotation | +0.006 | [−0.012, +0.023] | 0.048 | no | −0.0005 |
| Tabular + text / tabular + radar | +0.167 / +0.174 | both above 0 | 0.048 / 0.052 | **yes** | −0.0016 / −0.0018 |
| Without tabular (4) / weather only (3) | +0.995 to +1.560 / +4.794 to +5.047 | all above 0 | 0.048–0.070 | **yes** | −0.03 to −0.22 |

**Which validation conclusions hold in summer?** The same reading on both windows (architecture
and production rows: interval only, as in their rule; ablation rows: interval and seed spread):

| MAE difference (min) | Validation | Test | Holds |
|---|---|---|---|
| Cross-attention − late fusion | −0.029 [−0.056, −0.001] lower | −0.030 [−0.046, −0.012] lower | yes |
| Gated − late fusion | −0.008, within noise | −0.002, within noise | yes |
| Average − XGBoost | −0.200 lower | −0.300 lower | yes |
| Average − fusion | −0.040 [−0.069, −0.014] lower | +0.003, within noise | **no** |
| Fusion − XGBoost | −0.160 lower | −0.303 lower | yes |
| XGBoost + embeddings − XGBoost | +0.024 higher | +0.040 higher | yes |
| Without rotation / tabular only | +0.127 / +0.111 higher | +0.174 / +0.193 higher | yes |
| Tabular + rotation; without text slots | within noise | within noise | yes |
| Text source removed | +0.034 higher | +0.039, below the 0.048 spread | **no** |
| Without radar slots | −0.020 lower (better) | +0.021, within noise | **no** |
| Radar source removed | −0.012, within noise | +0.066 higher | **no** |
| No weather source | +0.049 higher | +0.205 higher | yes (×4) |
| No destination weather | +0.030, within noise | +0.061 higher | **no** |

- **Hold:** the architecture choice (the same 0.03 min), the production choice against XGBoost,
  the role of the earlier legs, and the uselessness of the text embeddings and of compressed
  embeddings in XGBoost.
- **Change in summer:** the radar source and the destination weather become meaningful and all
  weather matters four times more, through the parsed numbers; the winter hint that radar images
  hurt disappears; the average's MAE edge over the fusion is gone.
- "Text source removed" is not a reversed effect: it costs about the same in both seasons
  (+0.034 / +0.039 min); only the seed spread grew (0.023 → 0.048), so "no" means the difference
  is now below the noise bar, not that it changed sign.
- Nothing is re-chosen. For the record, the fusion and the average are 0.003 min apart on the
  test months, within the noise; the average ranks and calibrates better.

**Storm days** (thunderstorm at the origin that day) are far more common in summer: 194,778 test
flights on 136 days (270 hub-days; 16.5 % of the flights, 37.8 % late, mean delay 32.6 min),
against 5,940 flights on 7 days in validation. Seed 2026; intervals resample the storm days:

| Storm days | Storm MAE | Storm ROC-AUC | Mean prediction | Minus all (test) | Minus all (validation) |
|---|---|---|---|---|---|
| XGBoost (Phase 2) | 26.96 | 0.8578 | 18.92 | – | – |
| Average (production) | 26.58 | 0.8605 | 18.49 | – | – |
| Fusion: all modalities | 26.69 | 0.8584 | 18.05 | – | – |
| Without radar slots | 26.73 | 0.8581 | 18.36 | +0.05 [−0.04, +0.13] | −0.50 [−1.23, +0.02] |
| Radar source removed | 26.86 | 0.8564 | 17.95 | +0.17 [+0.07, +0.27] | −0.54 [−1.47, +0.13] |
| Without text slots | 26.67 | 0.8587 | 18.06 | −0.01 [−0.07, +0.04] | +0.02 [−0.11, +0.14] |
| Text source removed | 26.82 | 0.8556 | 17.51 | +0.13 [+0.02, +0.23] | −0.18 [−0.73, +0.15] |
| No weather source | 27.41 | 0.8432 | 15.85 | +0.72 [+0.56, +0.89] | −0.33 [−1.27, +0.34] |

- On summer storm days weather helps beyond luck: without any weather +0.72 min (ROC-AUC 0.8432),
  without the radar source +0.17, without the text source +0.13. In winter every interval
  contained 0.
- The image and text embeddings alone still add nothing (+0.05 and −0.01, within the noise): the
  radar signal on storm days is carried by the radar numbers (echo shares, strongest echo, trend).

**The April 2026 radar gap** (19 hourly national images missing on the server, 2026-04-01 20:00
→ 04-02 14:00 UTC): 5,239 test flights without their origin radar (5,100 also without the
destination radar), images and radar numbers alike. Two days are too few for day-block
intervals:

| Radar-gap flights (5,239) | Gap MAE | Gap ROC-AUC | Minus XGBoost (gap) | Minus XGBoost (all test) |
|---|---|---|---|---|
| XGBoost (Phase 2) | 17.91 | 0.8029 | – | – |
| Average (production) | 17.50 | 0.8098 | −0.41 | −0.300 |
| Fusion: all modalities | 17.38 | 0.8092 | −0.52 | −0.303 |
| Fusion: without radar slots | 17.47 | 0.8065 | −0.44 | −0.282 |
| Fusion: radar source removed | 17.49 | 0.8086 | −0.42 | −0.237 |
| Radar alone: ResNet18 (Phase 3) | 21.11 | 0.5000 | +3.20 | +4.732 |

The fusion trained with the whole-source dropout copes with the real outage: on the gap flights it
is 0.52 min below XGBoost (0.30 overall) and as good as the same architecture trained without any
radar. The radar-only network has nothing to use there: both of its slots are empty for all 5,239
flights (a slot needs all 3 frames; for 5,100 the destination frames also fall in the gap, the
other 139 fly to Alaska, Hawaii, Puerto Rico or the Virgin Islands, outside the radar image), so
it gives every gap flight the same prediction and its ROC-AUC is exactly 0.500.

**Calibration and cost at the frozen thresholds:**

| Test months | ECE (val / test) | F1 (val / test) | Cost / 1,000 (val / test) |
|---|---|---|---|
| XGBoost (Phase 2) | 0.0060 / 0.0049 | 0.584 / 0.651 | 95.6 / 95.3 |
| Fusion (cross-attention, seed 2026) | 0.0132 / 0.0092 | 0.583 / 0.653 | 95.7 / 94.9 |
| XGBoost + compressed embeddings | 0.0066 / 0.0048 | 0.583 / 0.650 | 95.9 / 96.0 |
| Average of XGBoost and the fusion | 0.0072 / **0.0037** | 0.586 / **0.655** | 94.8 / **94.7** |

- On the test months the average is the best calibrated model (on validation XGBoost was) and the
  cheapest (no alert: 267.0, alert on every flight: 146.6). By calibration bin the fusion alone is
  too confident above a chance of 0.6 (real late share 2–3 points lower), XGBoost slightly in the
  middle bins (up to 1.7 points), the average within 1.3 points everywhere.
- Costs barely moved from validation although "no alert" became more expensive (213.8 → 267.0):
  the alerts are worth more in summer.

**Where the production model is worse than XGBoost** (test months; every other month, hub and day
type is better on MAE, late-flight MAE and ROC-AUC):

| Where | Score | XGBoost | Average | Difference |
|---|---|---|---|---|
| JFK | MAE of the late flights (min) | 65.57 | 66.25 | +0.68 |
| May 2026 | MAE of the late flights (min) | 44.67 | 44.78 | +0.11 |
| CLT | MAE of the late flights (min) | 53.15 | 53.21 | +0.06 |
| Next legs | MAE of the next legs ≥ 15 min late (min) | 55.11 | 55.57 | +0.47 |

All four are large delays: the fusion alone misses them by more than XGBoost (late flights 48.87
vs 48.41 min); averaging removes most of the gap, not all of it. Serving the average also needs
both models.

**The Phase 3 models on the test months** (one modality each; constant 22.698 min):

| Test months | MAE (min) | ROC-AUC | Validation MAE |
|---|---|---|---|
| Tabular MLP (82 inputs) | 17.407 | 0.8421 | 15.128 |
| Rotation GRU / rotation numbers | 18.856 / 19.183 | 0.7777 / 0.7703 | 15.936 / 16.222 |
| Text: raw / raw stripped / decoded | 21.980 / 22.102 / 22.142 | 0.6671 / 0.6505 / 0.6493 | 18.199 / 18.259 / 18.278 |
| Parsed weather numbers | 22.233 | 0.6301 | 18.287 |
| Radar: ResNet18 / ConvNeXt-Tiny / small CNN / EfficientNet-B0 | 22.295 / 22.262 / 22.366 / 22.550 | 0.6267 / 0.6253 / 0.6075 / 0.6075 | 18.364 / 18.382 / 18.394 / 18.471 |
| Radar numbers | 22.352 | 0.5907 | 18.412 |

The tabular MLP alone also beats XGBoost on the test months; every weather model alone stays near
the constant. ConvNeXt-Tiny is 0.03 min below ResNet18 here (reported only: the encoders were
chosen by their rule on the summer window of 2025, and nothing is re-chosen).

**Checks and costs**
- Order enforced by code: the test inputs refuse to start unless the freeze verifies; the scoring
  refuses unless the test inputs are complete and the re-score passed with the same freeze and the
  same scoring code (SHA-256 of 18 files); the marker is created once (exclusive create) and a
  rerun scores only the models still missing.
- The test lock: `allow_test=True` appears only in `src/models/data.py`, `test_inputs.py` and
  `test_scoring.py`, plus, since part 4, the read-only `report_errors.py` (§20); a test scans
  every other file of `src/` and every notebook.
- Code since the freeze (listed in the marker): 3 new files (`test_inputs.py`, `test_scoring.py`,
  `report_test.py`) and 6 changed ones (an `allow_test` pass-through in `units.py`,
  `rotation.py` and `fusion.py`, two optional arguments of `embed.embed_radar`, a split of
  `production.model_frame`, a chart-title option in `report_phase4.py`). The bit-identical
  re-score is the proof that the scoring behaviour did not change.
- Disk: test inputs 3.2 GB, test results 2.6 GB. Notebook 06 (all four sections) runs in about
  5 min, peak 5.2 GB.

### 20. Where does the model fail?

**Main result.** The production model (the equal-weight average of XGBoost and the fusion) beats
XGBoost in every month, at every hub, at every time of day, on storm and clear days, for every
buffer length and during the radar gap, by 0.18 to 2.11 min. It is level with the fusion alone on
the test months (+0.003 min [−0.013, +0.016]). Its errors sit on the flights where little is known
2 h before departure, and above all on the few that leave hours late: the 1.8 % of flights 3 h
late or more cause 26.5 % of the error. The model often sees that they are at risk (it raises an
alert on 82.0 % of them, against 15.8 % of the on-time flights), but it cannot see how late they
will be: the predictions stop near one hour. The 20 worst flights left 26–73 h late; 18 are
American Airlines flights, 6 had an alert, and none had 60 min or more of delay known at
`T_pred`.

**How it was done.** `notebooks/07_error_analysis.ipynb` and `src/models/report_errors.py` read
the saved test predictions (`results_dir/<run>/test/`), `results_dir/phase4_test_flights.parquet`
and a few Gold columns of the test months (local hour, buffer, previous leg, delay known at
`T_pred`, origin radar at `T_pred`, and, for analysis only, the BTS cause columns and the
aircraft-swap details). Nothing is trained, scored or chosen; the module refuses to read the Gold
test rows before the one-time marker of part 3, and it never writes a file (tested). Three models
everywhere: the production average, XGBoost and the fusion (cross-attention, seed 2026). Intervals:
whole days resampled 1,000 times (seed 2026), only for groups spread over 10 days or more. The
notebook runs in about 2 min, peak 2.4 GB.

| Test months | MAE (min) | Late-flight MAE | Storm-day MAE | ROC-AUC | Next-leg MAE |
|---|---|---|---|---|---|
| Average (production) | 17.263 | 48.32 | 26.58 | 0.8450 | 20.047 |
| XGBoost | 17.563 | 48.41 | 26.96 | 0.8422 | 20.333 |
| Fusion | 17.261 | 48.87 | 26.69 | 0.8435 | 20.085 |

Average − XGBoost: MAE −0.300 [−0.313, −0.288], next leg −0.286 [−0.309, −0.265]. Average −
fusion: MAE +0.003 [−0.013, +0.016], next leg −0.039 [−0.070, −0.009]. The fusion misses the late
flights by the most.

**Where is each model weak?** MAE of average / XGBoost / fusion, the average − XGBoost difference
and the ROC-AUC of the three:

| Group | Flights | Late (%) | MAE (avg / XGB / fusion) | Average − XGBoost | ROC-AUC (avg / XGB / fusion) |
|---|---|---|---|---|---|
| Storm day | 194,778 | 37.8 | 26.58 / 26.96 / 26.69 | −0.38 [−0.42, −0.34] | 0.861 / 0.858 / 0.858 |
| Clear day | 986,970 | 24.5 | 15.42 / 15.71 / 15.40 | −0.28 [−0.30, −0.27] | 0.837 / 0.834 / 0.836 |
| Morning (before 12:00) | 463,007 | 16.4 | 12.77 / 12.94 / 12.78 | −0.18 [−0.19, −0.16] | 0.785 / 0.781 / 0.781 |
| Midday (12:00–16:59) | 328,526 | 29.4 | 17.99 / 18.35 / 17.97 | −0.36 [−0.39, −0.34] | 0.854 / 0.850 / 0.852 |
| Evening (17:00 or later) | 390,215 | 36.7 | 21.99 / 22.38 / 21.98 | −0.39 [−0.42, −0.37] | 0.854 / 0.850 / 0.852 |
| Buffer under 45 min | 114,401 | 38.8 | 14.41 / 14.92 / 14.31 | −0.51 [−0.54, −0.48] | 0.869 / 0.864 / 0.868 |
| Buffer 45–89 min | 631,660 | 22.9 | 12.61 / 12.88 / 12.58 | −0.27 [−0.29, −0.26] | 0.843 / 0.840 / 0.842 |
| Buffer 90 min or more | 146,619 | 21.2 | 14.35 / 14.66 / 14.34 | −0.31 [−0.33, −0.29] | 0.819 / 0.815 / 0.817 |
| No valid previous leg | 289,068 | 33.0 | 30.04 / 30.31 / 30.14 | −0.27 [−0.29, −0.25] | 0.815 / 0.814 / 0.812 |
| Previous leg in the air | 756,300 | 21.8 | 11.59 / 11.77 / 11.59 | −0.18 [−0.19, −0.17] | 0.826 / 0.822 / 0.824 |
| Previous leg arrived | 68,379 | 11.9 | 10.96 / 11.14 / 10.92 | −0.18 [−0.20, −0.17] | 0.692 / 0.687 / 0.686 |
| Previous leg late, still on the ground | 49,702 | 81.8 | 38.63 / 40.74 / 38.22 | −2.11 [−2.24, −1.98] | 0.884 / 0.859 / 0.888 |
| Previous leg not due yet | 18,299 | 35.2 | 15.46 / 16.72 / 15.01 | −1.26 [−1.36, −1.16] | 0.829 / 0.811 / 0.832 |
| No previous leg | 493 | 45.2 | 43.82 / 43.79 / 44.45 | +0.03 [−0.40, +0.45] | 0.646 / 0.649 / 0.639 |
| Radar gap (1–2 April) | 5,239 | 23.4 | 17.50 / 17.91 / 17.38 | −0.41 (2 days: no interval) | 0.810 / 0.803 / 0.809 |

- **Hubs and months:** the average beats XGBoost at all 10 hubs (from −0.18 min at SEA to −0.40 at
  CLT) and in all 6 months (−0.26 to −0.35). The hardest hubs are ORD, DFW, JFK and CLT (MAE
  19.8–20.5 min); JFK has the weakest ranking (ROC-AUC 0.809) and the largest misses on late
  flights (66 min). July is the hardest month (MAE 20.37 min), April the easiest (14.05).
- **The weak spots are the flights where little is known at `T_pred`:** no valid previous leg
  (MAE 30.0, 73 min on its late flights), morning flights (ROC-AUC 0.785; 37.6 % of them start
  their aircraft's chain, against 14–17 % later in the day) and a previous leg that already
  arrived (0.692: a late departure after an on-time arrival leaves little sign in the inputs).
- **The networks win most when a delay is already visible:** previous leg still on the ground and
  late (the fusion 38.2 min vs XGBoost 40.7; average −2.11) or not due yet (−1.26).
- **Where the average is not better than XGBoost:** on all flights, only the 493 without any
  previous leg (+0.03, within the noise). On the late flights alone, it misses by more than
  XGBoost in 10 groups, each by under 1 min: previous leg arrived (+0.82), JFK (+0.68), morning
  (+0.37), no previous leg (+0.32), previous leg in the air (+0.29), May (+0.11), buffer 90 min or
  more (+0.09), CLT (+0.06), no valid previous leg / broken link (+0.05). These are the groups
  where the delay is hardly visible at `T_pred`; the fusion, which predicts smaller delays, has the
  highest late-flight MAE of the three at 8 of the 10 hubs.

**Where does radar help?** The fusion with all modalities (seed 2026) against the same network
without the radar images (the radar numbers stay) and without the whole radar source; a positive
difference means removing radar makes the MAE worse. Strong echoes = 40 dBZ or more on at least
1 % of the origin radar image at `T_pred`:

| Test months, seed 2026 | Flights | MAE with radar | No radar images − with | No radar source − with | 3-seed mean (images / source) |
|---|---|---|---|---|---|
| Every test flight | 1,181,748 | 17.26 | +0.02 [+0.00, +0.04] | +0.07 [+0.04, +0.09] | −0.01 / +0.04 |
| Storm days | 194,778 | 26.69 | +0.05 [−0.04, +0.13] | +0.17 [+0.07, +0.27] | +0.04 / +0.22 |
| Storm-day afternoons (12:00–19:59) | 89,772 | 32.01 | +0.07 [−0.08, +0.23] | +0.32 [+0.14, +0.49] | +0.06 / +0.41 |
| Strong echoes near the origin at `T_pred` | 85,712 | 36.30 | +0.06 [−0.10, +0.22] | +0.23 [−0.03, +0.47] | +0.09 / +0.33 |
| Radar gap (no radar for any model) | 5,239 | 17.38 | +0.08 | +0.10 | +0.08 / +0.09 |

- Radar helps most on summer storm-day afternoons, through the radar numbers (+0.32 min when the
  source is removed; +0.41 over three seeds). The images add nothing measurable on any of these
  subsets (on all flights +0.02, interval just above 0 but below the 0.048 seed spread of §19).
- **The winter push does not come back:** on validation the radar source raised the storm-day
  predictions by 1.47–2.12 min (seeds 2026–2028) and the storm-day MAE by 0.28–0.54; on the test
  months it raises them by 0.10–0.44 min and lowers the storm-day MAE by 0.17–0.26. Summer storm
  days bring more and longer delays (194,778 flights, mean 32.6 min, median 3; validation 5,940
  flights, 21.6 and 1).

**The next leg (propagation),** 780,067 test flights with a next-leg label:

| Next legs | Flights | Late (%) | Next-leg MAE (avg / XGB / fusion) | Average − XGBoost |
|---|---|---|---|---|
| Delay known at `T_pred`: nothing | 205,250 | 29.7 | 24.44 / 24.74 / 24.52 | −0.29 [−0.32, −0.26] |
| on time or early | 326,468 | 18.8 | 15.91 / 16.11 / 15.93 | −0.20 [−0.23, −0.18] |
| under 15 min late | 117,770 | 27.4 | 18.48 / 18.70 / 18.52 | −0.22 [−0.25, −0.19] |
| 15–59 min late | 95,540 | 37.9 | 22.42 / 22.76 / 22.47 | −0.34 [−0.39, −0.31] |
| 60 min or more late | 35,039 | 53.3 | 31.65 / 32.74 / 31.58 | −1.09 [−1.18, −0.99] |
| Real next-leg delay: under 15 min | 570,434 | – | 6.99 / 7.55 / 6.68 | −0.56 [−0.59, −0.53] |
| 15–59 min | 137,748 | – | 24.19 / 23.23 / 25.66 | +0.96 [+0.91, +1.01] |
| 1–3 h | 59,732 | – | 75.89 / 76.16 / 76.25 | −0.27 [−0.40, −0.13] |
| 3 h or more | 12,153 | – | 311.42 / 312.92 / 310.00 | −1.50 [−1.92, −1.10] |
| Every late next leg (15 min or more) | 209,633 | – | 55.57 / 55.11 / 56.56 | +0.47 [+0.39, +0.54] |

- The next leg is hardest after a flight that starts a chain (MAE 24.53; nothing is known about
  the aircraft yet) and when the aircraft is already 60 min or more late (31.65); there the
  average gains the most over XGBoost (−1.09).
- **The +0.47 min on late next legs of §19 comes from the moderately late ones** (15–59 min:
  +0.96): the fusion predicts smaller next-leg delays than XGBoost (0.1 vs 2.2 min on the on-time
  next legs, 10.3 vs 11.5 on the 15–59-min ones), which wins on the on-time legs and loses there.
  On next legs late by 1 h or more the average is better again. Every model predicts 23–30 min for
  them (real mean 98 and 340 min).

**The 20 worst flights of the production model** (largest absolute error; equal errors ordered by
flight key, so the list is reproducible). Chance / alert = the model's chance of a delay of
15 min or more, and whether it reaches the best-F1 threshold frozen on validation (0.295): an
alert means "late", not "hours late". Known at `T_pred` = what the inputs said about the
aircraft (+ the swap pattern, analysis only); BTS causes = filled after the flight, analysis only;
reason = the first that applies of: event day, a delay of 60 min or more known at `T_pred`, the
aircraft-swap pattern of the previous link, the largest BTS cause (BTS does not record when a
problem started).

| # | Flight (local hour) | Real / predicted (min) | Chance / alert | Known at `T_pred` | BTS causes (min) | Reason |
|---|---|---|---|---|---|---|
| 1 | 25 Aug AA 1404 DEN-PHX 08h | 4,380 / −3 | 0.13 / no | long stop before (8.5 h), nothing known | airline 4,380, air traffic system 1 | airline problem (BTS cause) |
| 2 | 31 Jul AA 2922 SEA-ORD 06h | 3,143 / −3 | 0.10 / no | swap pattern: legs overlap | airline 2,872, late aircraft 271 | aircraft swap pattern |
| 3 | 30 Apr AA 767 SEA-DFW 11h | 2,595 / 35 | 0.88 / yes | previous leg in the air, +37 min | airline 2,543, late aircraft 52 | airline problem (BTS cause) |
| 4 | 28 Jul AA 683 JFK-MIA 13h | 2,044 / 30 | 0.56 / yes | swap pattern: previous leg ended at another airport | late aircraft 2,003, airline 9 | aircraft swap pattern |
| 5 | 09 May AA 3222 ATL-PHL 07h | 2,001 / −2 | 0.12 / no | long stop before (9.0 h), nothing known | airline 2,001, air traffic system 8 | airline problem (BTS cause) |
| 6 | 25 Apr AA 1647 DEN-ORD 10h | 1,958 / −0 | 0.12 / no | previous leg in the air, −5 min | airline 1,958, air traffic system 1 | airline problem (BTS cause) |
| 7 | 18 Jul OO 6324 SEA-LAX 14h | 1,910 / 8 | 0.42 / yes | swap pattern: previous leg ended at another airport | airline 1,910, air traffic system 52 | aircraft swap pattern |
| 8 | 21 Apr AA 1816 ATL-DFW 11h | 1,892 / −1 | 0.16 / no | previous leg in the air, −5 min | airline 1,868 | airline problem (BTS cause) |
| 9 | 31 Mar AA 1444 JFK-CLT 07h | 1,817 / −5 | 0.06 / no | long stop before (11.5 h), nothing known | airline 1,792 | airline problem (BTS cause) |
| 10 | 21 May AA 3249 ATL-DFW 11h | 1,816 / 1 | 0.16 / no | previous leg in the air, +6 min | airline 1,815, air traffic system 21 | airline problem (BTS cause) |
| 11 | 26 Mar AA 654 LAS-DFW 07h | 1,807 / −4 | 0.10 / no | long stop before (10.8 h), nothing known | airline 1,807, air traffic system 16 | airline problem (BTS cause) |
| 12 | 15 Aug AA 663 PHX-KOA 10h | 1,801 / 0 | 0.26 / no | swap pattern: previous leg ended at another airport | late aircraft 1,431, weather 370 | aircraft swap pattern |
| 13 | 31 Jul AA 1667 SEA-DFW 07h | 1,741 / −2 | 0.13 / no | long stop before (7.3 h), nothing known | airline 1,731 | airline problem (BTS cause) |
| 14 | 28 Jun AA 2748 SEA-DFW 05h | 1,739 / −3 | 0.10 / no | long stop before (4.2 h), nothing known | airline 1,731 | airline problem (BTS cause) |
| 15 | 29 Apr AA 2021 DEN-ORD 17h | 1,697 / 27 | 0.87 / yes | previous leg in the air, +19 min | airline 1,628, late aircraft 42 | airline problem (BTS cause) |
| 16 | 14 Aug AA 573 DEN-CLT 06h | 1,665 / −4 | 0.10 / no | swap pattern: previous leg ended at another airport | airline 1,665, air traffic system 65 | aircraft swap pattern |
| 17 | 06 Jul AA 1356 ATL-DFW 16h | 1,725 / 57 | 0.73 / yes | swap pattern: previous leg ended at another airport | late aircraft 1,678, airline 45 | aircraft swap pattern |
| 18 | 27 Apr OH 5051 ATL-DCA 10h | 1,642 / −5 | 0.08 / no | previous leg in the air, −4 min | airline 1,639 | airline problem (BTS cause) |
| 19 | 01 Mar AA 2258 LAS-ORD 06h | 1,585 / −4 | 0.08 / no | long stop before (5.6 h), nothing known | airline 794, late aircraft 779 | airline problem (BTS cause) |
| 20 | 17 May AA 600 ORD-RDU 20h | 1,586 / 5 | 0.30 / yes | previous leg in the air, −6 min | airline 1,586, air traffic system 13 | airline problem (BTS cause) |

- **The model raised an alert on 6 of the 20** (chance 0.30–0.88): 3 of the 14 airline problems
  and 3 of the 6 swap patterns. Two of these flights had a previous leg that had already left late
  (+37 min, AA 767; +19 min, AA 2021). None had 60 min or more of delay known at `T_pred`.
- **Two reasons cover all 20:** an airline problem (BTS cause; 14 flights, median 30 h late) and
  the aircraft-swap pattern (6 flights, median 31 h; in 3 of them BTS blames a late aircraft).
  None fell on an event day (no event day lies in the test months), and weather was never the main
  cause.
- **American Airlines** runs 20.8 % of the test flights but 36.8 % of the flights 6 h or more late,
  and 18 of the 20 worst. BTS records these flights as very long delays, not as cancellations, so
  they keep a delay label.

**What can be foreseen 2 h before departure?**

| Real delay | Flights (share) | Share of the error (%) | Mean real delay | Mean prediction (avg / XGB / fusion) | Alert raised (%) | 60+ min known at `T_pred` (%) | Swap pattern (%) |
|---|---|---|---|---|---|---|---|
| On time (under 15 min) | 866,211 (73.3 %) | 25.3 | −2.2 | 1.0 / 1.8 / 0.3 | 15.8 | 3.2 | 2.5 |
| 15–59 min | 199,448 (16.9 %) | 20.3 | 31.6 | 18.3 / 18.7 / 17.9 | 63.3 | 11.4 | 10.9 |
| 1–3 h | 95,030 (8.0 %) | 27.9 | 99.3 | 44.4 / 43.5 / 45.3 | 80.8 | 27.1 | 25.6 |
| 3–6 h | 16,631 (1.4 %) | 14.4 | 236.5 | 60.4 / 57.5 / 63.2 | 83.9 | 24.1 | 35.7 |
| 6 h or more | 4,428 (0.4 %) | 12.1 | 602.3 | 44.9 / 43.6 / 46.2 | 75.0 | 17.7 | 42.6 |

- **The 1.8 % of flights 3 h late or more cause 26.5 % of the error.** The model often sees that
  they are at risk: it raises an alert on 82.0 % of the 21,059, against 15.8 % of the on-time
  flights. It cannot see how late they will be: the predictions grow with the real delay up to the
  3–6 h flights (about 60 min predicted), then fall back: flights 12 h or more late get about
  42 min against a real 939. Only 18–24 % of these flights had a delay of 60 min or
  more known at `T_pred`; 36–43 % show the swap pattern. The inputs never name this pattern, but
  they do say that the link to the previous flight is broken, so the model sees a part of it (see
  the hindsight check below).
- **A known delay does not carry over in full:** for the 8,010 flights whose aircraft was already
  3 h or more late at `T_pred` (352 min on average), the real delay has a median of 53 min (mean
  88): airlines swap aircraft or recover time. The production model predicts 74 min on average.
  A model trained on the absolute error predicts a typical value, and 2 h ahead the inputs rarely
  support more than about an hour.

**Does the tail number give the model hindsight?** BTS `Tail_Number` is the aircraft that really
flew, not the one planned at `T_pred`. When an airline swaps aircraft, the link to the previous
flight often looks impossible (the flights overlap or leave under 20 min in between, or the previous
one ended at another airport: the swap pattern; a flight missing from BTS can look the same). The
model is not told this reason, but it does see a broken link, and the swap may have been decided
after `T_pred`. The scores with and without these flights (the other broken links are stops of more
than 4 h):

| Test months | Flights | Late (%) | Mean chance given (%) | MAE (avg / XGB) | Average − XGBoost | ROC-AUC (avg / XGB) | Alert raised, 3 h+ late (%) |
|---|---|---|---|---|---|---|---|
| Every test flight | 1,181,748 | 26.7 | 26.9 | 17.263 / 17.563 | −0.300 [−0.313, −0.288] | 0.8450 / 0.8422 | 82.0 |
| Without the swap pattern | 1,105,919 | 23.7 | 25.2 | 14.034 / 14.331 | −0.297 [−0.309, −0.284] | 0.8351 / 0.8320 | 78.8 |
| Swap pattern only | 75,829 | 71.1 | 51.7 | 64.362 / 64.707 | −0.346 [−0.410, −0.276] | 0.7149 / 0.7119 | 87.4 |
| Other broken links | 212,746 | 19.4 | 25.7 | 17.772 / 18.016 | −0.244 [−0.270, −0.217] | 0.7715 / 0.7708 | 70.4 |

- **The gain over XGBoost does not come from the swaps:** it is 0.30 min with or without them.
- **The scores do include some hindsight:** without these flights the ROC-AUC is 0.010 lower, and
  the share of the flights 3 h late or more that get an alert falls from 82.0 to 78.8 %.
- The lower MAE without them is not an improvement: they are simply the hardest flights.
- This check has a limit: BTS does not say when a swap was decided, and a swap that leaves a
  possible schedule cannot be seen in its data, so it stays in every row. In real use, the airline's
  planned aircraft would replace the tail number.

---

## Phase 5 · Explanations (validation)

### 21. Which facts move the predicted chance?

**Main result.** The aircraft's previous flights move the chance of 15+ minutes late by far the
most: 0.87 log-odds per flight on average, three times more than any other group of facts, and
they are the strongest reason for 71 % of the flights. Then come the delays already known at the
origin and the planned ground time (0.29 each) and the airline and route (0.26). On an ordinary
winter flight, weather and radar count little. The permutation importance of section 6 gives
almost the same order.

**How it was done.** The API gives the reasons of each prediction (`src/explain/reasons.py`). They
explain the XGBoost chance model, half of the production average. XGBoost computes the
contribution of each of its 81 inputs itself (its SHAP value, in log-odds: +0.7 doubles the odds
of a late departure, −0.7 halves them). The inputs are put in 8 groups, and the contribution of a
group is the sum of those of its inputs. The table gives the average size of this sum, whatever
its sign, over a fixed random 10 % of the validation flights (33,337 flights, all 59 days, seed
2026; standard error 0.004 at most). The last column adds up the ROC-AUC drops of section 6 over
the inputs of the group. Nothing is trained or chosen, and no test month is read. Every number of
this section comes from one command, about 1 minute: `python -m src.explain.global_view`.

| Group of facts | Inputs | Average size of the contribution (log-odds) | Strongest reason for (% of the flights) | ROC-AUC drop, added up |
|---|---|---|---|---|
| the aircraft's previous flights | 8 | 0.87 | 71.3 | 0.115 |
| delays already known at the origin | 1 | 0.29 | 4.7 | 0.025 |
| planned ground time | 1 | 0.29 | 8.0 | 0.040 |
| airline and route | 4 | 0.26 | 3.2 | 0.037 |
| traffic | 4 | 0.22 | 7.9 | 0.019 |
| date and time | 5 | 0.14 | 3.1 | 0.008 |
| weather and radar at the origin | 28 | 0.14 | 1.2 | 0.006 |
| weather and radar at the destination | 30 | 0.10 | 0.5 | 0.004 |

- **One difference between the two measures:** the delays already known at the origin move the
  predictions as much as the planned ground time, but shuffling them costs less (0.025 against
  0.040). A contribution says how far a group moves the predictions; a permutation says how much
  worse the model ranks the flights without one input. The added-up drops can be too low for a
  group whose inputs repeat each other, such as the delay of the previous leg and the largest delay of
  the chain.
- **The average hides the storms.** With a thunderstorm reported or forecast at the origin (149 of
  the 33,337 flights), weather and radar at the origin add 1.08 on average, which almost triples
  the odds. Validation is winter: section 19 measures the weather in summer.

**Do these reasons hold for the production average?** They explain only one of its two halves, so
the two were compared on the 333,366 validation flights, with their saved predictions:

- the correlation of the two chances is 0.965;
- they are more than 0.2 apart on 1.7 % of the flights and on 6.9 % of the alerts of the average.
  The answer of the API then carries a warning;
- at the alert threshold of the average (0.295), XGBoost alone also gives 95.7 % of its alerts.

**Limits**

- A reason is what moved the model, not a proven cause of a delay.
- Inputs that go together share their contributions: the number of departures of the last 2 hours,
  in "traffic", mostly follows the hour of the day. A group is easier to trust than a single fact.
- A missing source moves the model too, and it can stand for something else: 94 % of the
  validation flights without a radar image of the destination go to 13 airports outside the radar
  composite (Honolulu, San Juan, Anchorage and others). The answer says "missing", never "no
  storm".

### 22. Can the written explanations be trusted?

**Main result.** An LLM may write only the sentences about the reasons, and a check by code reads
them before they are shown. This check refused each of the 47,443 mistakes put on purpose in good
texts, and all 6,000 texts of our own code pass it. How many texts of the LLM pass is **to be
measured** (measure 3). Our own text stays the default.

**How it works.** The answer of the API carries a short text. Our code always writes the first
sentence (the prediction) and the last one (the next flight). In between, each main reason gets one
sentence, from our code or, when the caller asks, from an LLM (`src/explain/llm.py`:
`openai/gpt-oss-120b`, called through Groq). Both receive the same small fact sheet
(`src/explain/briefing.py`), which holds the reasons and nothing else. In the sheet, the words that
hold the meaning are locked: "it is in the air on its [previous flight], which [left 4 min early]".
The name of the reason and its direction ("[raises] the chance") are locked too, and our code chooses
the form of the verb. The check takes the locked words out of a sentence. It refuses the sentence when
one of them is missing, or when what is left holds a number or a word that is neither in these facts
nor in a short list of ordinary words. It also refuses a fact told about another flight, and a wrong
link with the reason before: "also" when they go opposite ways, "but" when they go the same way.

**Why the LLM writes only the reasons.** In a first version it wrote the whole text: 52 of 60 texts
were accepted. In all 60, its first and last sentences were exactly ours. So it added nothing there,
while Groq received the flight number and the predicted numbers, and the check had to read them again.

**How it was measured.** On validation flights with a fixed seed, from the saved predictions of the
production model and the reasons of its XGBoost half. Nothing is trained and no test month is read.
Two commands: `python -m src.explain.text_quality` (measures 1 and 2, about 1 minute), and the same
with `--llm final` (measure 3). Only the sentences about the reasons are measured. The answers of the
LLM are saved, so a flight is not asked twice with the same model and the same instruction.

**1. Our own text.** 6,000 random flights: all 6,000 texts pass the check.

**2. The check.** One mistake is put in each of these 6,000 good texts, one kind at a time. Some
texts cannot have every kind: with a single reason, there is no other reason to take a number from.

| Mistake | Texts | Refused by the check of the first version (%) | Refused now (%) |
|---|---|---|---|
| a changed digit in a number | 5,839 | 100 | 100 |
| a number taken from another reason | 3,948 | 100 | 100 |
| a number taken from the same reason | 3,973 | 100 | 100 |
| a number moved to another flight | 4,709 | 40 | 100 |
| "early" and "late" swapped | 4,558 | 100 | 100 |
| "raises" and "lowers" swapped | 5,747 | 100 | 100 |
| a verb in the wrong form ("the delays raises") | 5,747 | 0 | 100 |
| "also" for a reason that goes the other way | 3,605 | 0 | 100 |
| "but" for a reason that goes the same way | 3,317 | 0 | 100 |
| an invented cause (crew shortage, snow, strike ...) | 6,000 | 100 | 100 |

A locked fact that changes by one sign is not recognised any more, which explains most of these
numbers. They show that the code has no hole for these mistakes, not that every mistake is foreseen.
Four lines were added because the first version let such sentences pass:

- "It is in the air on its previous flight, and this flight left 45 min late." Now, between two
  locked parts of a fact, only the words of this fact and a few links may stand, and a sentence
  cannot use the word "flight" more often than its facts do.
- "The main reason is its aircraft, which lowers the chance ... The delays already known at PHX also
  raise the chance ..." The LLM really wrote this while its instruction was being tuned. Now our code
  chooses the link ("also" or "on the other hand"), and a wrong one is refused both ways.
- "The traffic also raise the chance." This is bad English, not a false fact. The verb is copied now.

**3. The LLM.** To be measured on 60 new flights: 20 low, 20 watch and 20 alert, none of the 86
already asked. 20 other flights served to write its instruction.

**Limits**

- The check cannot judge the English, and it would accept a wrong link made of ordinary words only,
  such as "because of this" between two reasons.
- Validation is winter: few of these texts speak of a storm. Tests on hand-made flights cover the
  phrases about storms.
- The text explains what moved the model, not the proven cause of a delay (§21).

---

## Limitations

- Airport state is measured at the origin only. A destination version (share of the
  destination's departures already ≥ 15 min late at `T_pred`) showed a small unused signal on
  validation: +2.4 points of real late rate vs predicted in the 10 % most disrupted cases, at
  most +0.0007 ROC-AUC; listed as future work.
- Every choice was made on winter validation (January–February: 7 storm days). The summer test
  months show that weather matters more than validation could tell (§19: removing every weather
  input costs 0.205 min instead of 0.049), but nothing was re-chosen on them. A choice made with a
  summer validation window might weigh the weather sources differently.
- The test months end in August 2026 (the last BTS month published): September and October 2026
  are in the test split but not scored yet.
- The alert thresholds were chosen on validation (21.4 % late) and used unchanged on the test
  months (26.7 % late); a threshold re-tuned on summer data could do better, but would be a test
  choice.
- The size of very long delays is out of reach 2 h before departure: the 1.8 % of test flights 3 h
  late or more cause 26.5 % of the error; the model raises an alert on 82.0 % of them, but the
  predictions stay near one hour (§20). BTS also keeps flights that leave a day or more late as
  delays (26–73 h among the 20 worst): the inputs can show a risk, not a delay of that size.
- **The scores include some hindsight from the tail number.** BTS gives the aircraft that really
  flew, so a swap decided after `T_pred` can reach the inputs as a broken link. Without the
  flights that show this pattern (6.4 % of the test flights) the ROC-AUC is 0.8351 instead of
  0.8450, while the gain over XGBoost stays at 0.30 min (§20). Swaps that leave a possible
  schedule cannot be found in BTS data; in real use, the airline's planned aircraft would
  replace the tail number.

---

## Notes for the next phases

- **Missing values:** XGBoost handles NaN natively. In the gust and ceiling inputs NaN means
  "no gust" / "no ceiling", not "unknown" (`inputs.json` → `nan_means_none`). Done for the
  Phase 3 networks: a 0/1 "reported" input next to a filled value (`src/models/tabular.py`).
- **Unseen categories:** levels come from the training rows only; a destination seen only later
  (validation: LWB, PAH, SHD) becomes missing.
- **Test predictions:** every frozen model's test predictions are in
  `results_dir/<run>/test/predictions.parquet`, the storm-day and radar-gap flags of every test
  flight in `results_dir/phase4_test_flights.parquet`. The error analysis (§20,
  `src/models/report_errors.py`) reads them and never scores a model again; the replay demo of
  Phase 5 can read them the same way.
