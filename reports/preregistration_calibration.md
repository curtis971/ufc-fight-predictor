# Pre-registration: would a calibration step help?

Date: **2026-11-29**. Written and committed before the code below was written or run.
Everything here is fixed now; nothing is changed after seeing the result.

## The question

The model's confidence tiers and calibration chart (walk-forward, 2,538 fights) look
well calibrated: for example, favourites given 60-70% won 65.7% of the time. Would
re-scaling the model's log-odds with one fitted number (Platt-style scaling, slope only)
give better probabilities? If the model is slightly over- or under-confident in a
consistent way, it should; if it is already well calibrated, it should not.

## The one candidate: `platt_slope`

For each walk-forward fold (test year Y):

1. **Base model:** exactly the baseline (train.py's `FEATURE_COLS` and `make_model`),
   fitted on all fights before 1 January Y, both corner orders. Its log-odds for a
   fight is `z` (the model's `decision_function`; no intercept, so swapping the
   corners gives exactly `-z`).
2. **Calibration data, out of fold and inside the fold's own training data:** for each
   of the **5 calendar years before Y** (Y-5 to Y-1), a base model is fitted on all
   fights before 1 January of that year and predicts that year's fights. These
   out-of-fold log-odds `z` and results `y`, pooled over the 5 years, are the
   calibration data. Every one of these fights is before 1 January Y, so the test year
   is never seen. Rows are the same as the harness's (fights with a result, from
   1 Jan 2001).
3. **Slope:** one number `a`, fitted by maximum likelihood of `p = sigmoid(a · z)` on
   the calibration data, each fight used in both corner orders (`(z, y)` and
   `(-z, 1-y)`), **no intercept**, `a` searched in [0.05, 10]. This is the same fit
   as the harness's `fit_temperature`.
4. **Prediction for the test year:** `p = sigmoid(a · z)`, computed from `|z|` and
   mirrored, so swapping the corners gives exactly `1 - p`.

**The first test year (2022)** is handled exactly like the others: its calibration
years are 2017-2021, predicted by models trained only on fights before each of those
years. No test year uses another test year's predictions, so no year needs special
treatment. Fold by fold the calibration years are: 2022: 2017-2021; 2023: 2018-2022;
2024: 2019-2023; 2025: 2020-2024; 2026: 2021-2025. (Earlier test years' fights can
serve as calibration data for later folds, because they are before that fold's 1 Jan.)

A slope only can't change which fighter is favoured, so **accuracy is the same as the
baseline's** by design; only the probabilities change. `a < 1` means the model is
over-confident (its chances get pulled towards 50%), `a > 1` that it is under-confident.

**Related, for honesty:** the harness's existing `temperature` candidate is the same
kind of slope-only rescaling, fitted on the final 12 months of each fold's training
data with a model trained on the months before. It has never been logged in
`reports/experiments.csv` and is not run here. `platt_slope` is the one candidate.

## Test

- **Walk-forward**, exactly as `src/evaluate.py`: test years 2022-2026 (to 21 Nov),
  each predicted by models trained only on fights before 1 January of that year, the
  base model refitted per fold, both corner orders in training. 2,538 test fights. The
  baseline is the current model on the same fights.
- **Metric:** log loss (lower is better). Accuracy and Brier score are shown too.
- **Comparison:** paired bootstrap of the per-fight log loss difference
  (candidate − baseline), **2,000 resamples, seed 20261126**, 95% percentile interval.
- **PROMOTE only if both:** the whole 95% interval is below 0, **and** the candidate
  has a lower log loss than the baseline in **at least 4 of the 5** test years ("better
  in a year" = the candidate's mean log loss over that year's test fights is strictly
  lower than the baseline's on the same fights). Anything else is DON'T PROMOTE.
  Nothing is promoted automatically: the app and the saved model are not changed.
- **Run once.** No tuning: not the number of calibration years, not the slope bounds,
  not an intercept. If a bug is found, it is fixed and the run repeated, and the report
  says so.
- **Also reported:** the fitted slope `a` in each fold, with the number of calibration
  fights, in plain words (over- or under-confident).
- Not a candidate in the pre-registered retest (`reports/preregistration_after_refresh.md`):
  it is not added to that list, and nothing bypasses its guards. The data ends on
  21 Nov 2026; the retest fights are not in it.

## Warning: multiple testing

The five test years are the same years used to judge every earlier experiment (rating
variants, feature groups, gradient boosting, the ablation, age x weight class). With
that many comparisons on the same fights, one can pass by chance. **Even a PROMOTE here
would only mean "worth retesting on fresh fights", never "proven".**
