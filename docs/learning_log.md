# Learning log

One entry per work session, newest first. Short is fine: the goal is to be able to explain
every step without notes (docs/project_plan.md, "explain-it test").

---



## Template (copy this block for each new entry)

### YYYY-MM-DD: <short title>

**What I did**
-

**What I learned**
-

**Open questions**
-

---

## 2026-11-21 · Chain-break threshold = 4 h (notebook 01, section 9)
Chosen on July 2025 (training period, so no leakage).
Clue 1: the ground-time histogram has its emptiest zone at 4.0–4.5 h, between turnarounds (30–90 min) and overnight stops (6–12 h).
Clue 2: after a late arrival, the extra risk that the next leg leaves
= 15 min late is +11 points at 3–4 h, +4 at 4–5 h, ~0 at 6–12 h.

The small gap at 12–24 h (+4) comes from bad days (storms, airline recovery), not from the plane itself.
Result with 4 h: 70.5 % of links valid; the 4 h rule breaks 22.3 % of links.
Provisional: recheck on all months, and compare 4 h vs 24 h on validation in Phase 2.

## 2026-11-26 · Rule for the 1-year vs 2-year experiment (decided before any result)
Question: does training on 2024 + 2025 beat training on 2025 only?

Rule: 2024 + 2025 is kept only if the 95 % day-block bootstrap interval of MAE(2 years) − MAE(1 year) on validation is entirely below 0. Otherwise, training uses 2025 only.

Why written now: choosing the rule after seeing the result would be cheating (picking whatever looks best).

Day-block bootstrap: the 59 validation days are resampled with replacement 1,000 times (fixed seed), so the interval shows how much the difference changes from one set of days to another.

  ## 2026-11-27 · Rule for the 4 h vs 24 h chain check (decided before any result)
Question: does a chain threshold of 24 h beat the 4 h chosen in notebook 01?

Rule: 24 h replaces 4 h only if the 95 % day-block bootstrap interval of MAE(24 h) − MAE(4 h) on validation is entirely below 0. Otherwise 4 h stays.

Same training months, same XGBoost settings, same 59 validation days: only the threshold changes

  ## 2026-11-29 · Rule for the Phase 3 encoder choice (decided before any text or radar result)

Image: frozen ResNet18 is the default. The small CNN replaces it only if the 95 % day-block interval of MAE(small CNN) − MAE(ResNet18) is entirely below 0 on the summer window (train 2024-01 → 2025-05, evaluate 2025-06 → 2025-08) AND the same difference on validation is not entirely above 0.
Text: the decoded sentence is the default. Raw text replaces it only under the same two conditions.
Text vs parsed numbers and radar images vs radar numbers are reported, not used to decide. Whether text and radar add anything on top of the tabular inputs is measured in Phase 4.
Why the summer window decides: validation is January–February (thunderstorms in 0.3–0.4 % of its rows) and the test months are March–August.
Whole days resampled 1,000 times, seed 2026, with the project's bootstrap function

**Addendum (2026-11-30, written before the stripped-text check).** The raw METAR text starts with the station id and the report time (e.g. KBWI 051954Z), and the raw TAF groups carry their times (e.g. FM071900, 0720/0724). The tabular inputs already know the airports and the hour, so part of the raw text's lead over the decoded sentence may come from where and when, not from the weather. A lookup with no weather at all (training late rate per origin + destination + hour) already reaches about the same validation ROC-AUC as the raw text (0.617 vs 0.618). Rule for the text used in the fusion: the candidates are the raw text with the station id and every day/time group removed ("raw stripped") and the decoded sentence. The decoded sentence is the default. Raw stripped replaces it only if the 95 % day-block interval of MAE(raw stripped) − MAE(decoded) on the summer window (train 2024-01 → 2025-05, evaluate 2025-06 → 2025-08) is entirely below 0 AND the same difference on validation is not entirely above 0. Whole days resampled 1,000 times, seed 2026, with the project's bootstrap function. The first raw-vs-decoded result stays reported as it is.

**Addendum 2 (2026-11-30, written before the extra image encoders run).** Two more frozen ImageNet encoders are compared with ResNet18: EfficientNet-B0 and ConvNeXt-Tiny (torchvision weights, same 128 px radar triples, same head, same settings). Each one replaces ResNet18 only under the same rule as the small CNN: the 95 % day-block interval of its MAE minus the MAE of ResNet18 on the summer window (train 2024-01 → 2025-05, evaluate 2025-06 → 2025-08) is entirely below 0 AND the same difference on validation is not entirely above 0. If more than one passes, the one with the lowest summer-window MAE is used. With several challengers, one could pass by luck; this risk is accepted and reported.

## 2026-11-30 · Rule for the Phase 4 fusion choices (decided before any fusion result)

Architecture: late fusion (each modality projected, concatenated, then a small network) is the default. The challengers are cross-attention fusion and gated fusion. A challenger replaces late fusion only if the 95 % day-block interval of MAE(challenger) − MAE(late fusion) on validation (January–February 2026) is entirely below 0. If more than one passes, the one with the lowest validation MAE is used.
Production model: XGBoost (main_2024_2025) is the default. The challengers are the chosen fusion, XGBoost with the text and radar embeddings added as compressed features, and the equal-weight average of XGBoost and the chosen fusion. A challenger replaces XGBoost only if the 95 % day-block interval of its MAE minus the MAE of XGBoost on validation is entirely below 0. If more than one passes, the one with the lowest validation MAE is used.
Decisions use seed 2026; seeds 2027 and 2028 are reported to show the run-to-run spread.
The 15 modality combinations and the other ablations are reported, never used to choose. A difference is called meaningful only if its interval excludes 0 and it is larger than the seed spread.
The test months are opened once, after every choice is frozen. Nothing is chosen or changed on them.
Whole days resampled 1,000 times, seed 2026, with the project's bootstrap function.

Addendum (2026-12-01, after the part 2 runs, before the test months were opened): the seed spread of a difference is the larger of the two models' MAE ranges (largest − smallest over seeds 2026, 2027 and 2028).