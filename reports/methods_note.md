# Methods note (source text)

Source text for the project's methods note, kept in the repository so it is versioned
with the code. Last updated 29 Nov 2026. Every number here comes from a file in
`reports/` or `models/`.

## Data

- UFCStats fight data: the Kaggle dataset "UFC DATASETS 1994-2026" (CC0) to 8 Aug 2026,
  then fights from 15 Aug to 21 Nov 2026 converted from the Greco1899/scrape_ufc_stats
  GitHub data (same UFCStats pages). UFC events only: 9,002 fights, 1993 to 21 Nov 2026.
- 10 fights from Aug-Nov 2026 are missing because a fighter couldn't be identified by
  name without guessing (`missing_fights_after_refresh.md`).
- A read-only sanity check (`data_checks.md`) found no problem in any walk-forward
  test fight.

## Features and model

- Every input is known before the fight: running stats and ratings use earlier fight
  nights only (tested for leakage).
- Model: logistic regression on red-minus-blue differences of 14 inputs (Glicko rating,
  age, height, reach, stance, striking and grappling rates, layoff, finish rate), no
  intercept, each training fight used in both corner orders, so swapping the fighters
  swaps the probabilities exactly.
- The ablation (`feature_ablation.md`) found age and the Glicko rating carry most of it.

## Evaluation

- Walk-forward: each year 2022-2026 is predicted by a model trained only on fights
  before 1 January of that year; the five years are pooled (2,538 fights).
- Headline: 63.44% accuracy, log loss 0.6398, Brier 0.2245 (`walk_forward.json`).
  A coin flip scores 0.693.
- Confidence tiers (favourite's chance; `walk_forward_predictions.csv`): coin flip
  (under 55%) 53.9% accurate over 723 fights, lean (55-65%) 62.7% over 1,071, strong
  (over 65%) 73.8% over 744; the strong and lean 95% intervals don't overlap.
- Candidates are compared with a paired bootstrap of the per-fight log loss difference
  (2,000 resamples, seed 20261126). A candidate is promoted only if the whole 95%
  interval is below 0 and it is better in at least 4 of the 5 years. Nothing is
  promoted automatically.

## Pre-registration

New tests are written down and committed before they are run, then run once. The five
test years are shared by every experiment, so even a pass would only mean "worth
retesting on fresh fights".

- **Retest on fresh fights** (`preregistration_after_refresh.md`): gradient boosting,
  damage, grappling style, matchup and a lean model, on fights after 21 Nov 2026 only,
  once 300 decided fights exist, with a 99% interval. Guards stop the retest if any
  candidate changes, stop comparing them on retest fights beforehand, and allow one run.
- **Age x weight class** (`age_by_weight_class.md`): null result, −0.00013 log loss
  (−0.00073 to +0.00050), better in 3 of 5 years. Descriptively, each year of age
  difference counts for a little less in the heavy divisions (−0.052 per year vs −0.070
  middle and −0.074 lighter), with overlapping intervals.
- **Calibration** (`calibration_test.md`): slope-only Platt scaling fitted on
  out-of-fold predictions from the 5 years before each test year. Null result:
  +0.00043 (−0.00049 to +0.00147), better in 2 of 5 years. The fitted slopes ran from
  0.90 to 1.15, with no consistent direction.

## Uncertainty shown in the app

- Ranges: the 10th to 90th percentile of 200 bootstrap refits of the model (seed
  20261129); typically about 5 points wide for active fighters. They cover how much the
  estimate depends on which past fights were used, not injuries, camp changes or luck.
- Fighter rating charts show rating ± 1.96 × the Glicko rating deviation.
