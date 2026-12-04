# Calibration test: slope-only Platt scaling (pre-registered)

Rules: `reports/preregistration_calibration.md` (committed before this code was written). Code: `src/calibration_test.py`. Run once.

## Walk-forward result

| | Fights | Accuracy | Log loss | Brier |
|---|---:|---:|---:|---:|
| Current model (baseline) | 2,538 | 63.44% | 0.6398 | 0.2245 |
| platt_slope | 2,538 | 63.44% | 0.6402 | 0.2246 |

| Test year | Fights | Baseline log loss | Candidate log loss | Candidate better |
|---|---:|---:|---:|---|
| 2022 | 506 | 0.6399 | 0.6419 | no |
| 2023 | 504 | 0.6491 | 0.6497 | no |
| 2024 | 513 | 0.6388 | 0.6399 | no |
| 2025 | 513 | 0.6310 | 0.6296 | yes |
| 2026 | 502 | 0.6402 | 0.6400 | yes |

Log loss difference (candidate − baseline, negative = candidate better): **+0.00043**, 95% interval **[-0.00049, +0.00147]** (paired bootstrap, 2,000 resamples, seed 20261126). Better in **2 of 5** test years.

Rule: PROMOTE only if the whole 95% interval of (candidate - baseline) log loss is below 0 AND the candidate has lower log loss in at least 4 of 5 test years.

**Verdict: DON'T PROMOTE.**

## Fitted slope per fold

`a` < 1 = the model was over-confident on the calibration years (its chances get pulled towards 50%); `a` > 1 = under-confident.

| Test year | Calibration years | Calibration fights | Slope a | In plain words |
|---|---|---:|---:|---|
| 2022 | 2017-2021 | 2,362 | 0.900 | slightly over-confident (a 70% pick becomes 68.2%) |
| 2023 | 2018-2022 | 2,422 | 0.935 | slightly over-confident (a 70% pick becomes 68.8%) |
| 2024 | 2019-2023 | 2,457 | 0.948 | slightly over-confident (a 70% pick becomes 69.1%) |
| 2025 | 2020-2024 | 2,464 | 1.083 | slightly under-confident (a 70% pick becomes 71.4%) |
| 2026 | 2021-2025 | 2,533 | 1.151 | under-confident (a 70% pick becomes 72.6%) |

This is a **null result**: rescaling the model's log-odds did not clearly improve its probabilities. That is a useful finding: it supports reading the model's percentages at face value.

A slope can't change which fighter is favoured, so accuracy is the same as the baseline's except for exact 50% fights. The app and the saved model are unchanged.

<!-- The reading below was written by hand after the single run; rerunning the script would overwrite this file. -->

## Reading

- **Null result.** Rescaling made the probabilities slightly worse on average (+0.00043 log loss, 95% interval
  -0.00049 to +0.00147) and better in only 2 of 5 years. No bug was found; the run was not repeated.
- **Why:** the fitted slope doesn't point one way. Fitted on the years before 2022-2024 it was below 1 (the model
  looked slightly over-confident then: a 70% pick would become 68-69%); fitted on the years before 2025-2026 it
  was above 1 (slightly under-confident: 70% would become 71-73%). A correction learned from the past therefore
  pushed the wrong way often enough to cost a little. Taken together, the model's raw percentages are about as
  well calibrated as a one-number correction can make them.- **An earlier, related run:** the harness's `temperature` candidate (also a slope-only rescaling, fitted on the
  final 12 months of each fold's training data) was run once on 26 Nov 2026, against the old Elo baseline,
  before `reports/experiments.csv` existed (`reports/compare_temperature.json`): -0.00074 (-0.00267 to
  +0.00129), DON'T PROMOTE. The pre-registration's "never been logged in experiments.csv" is true, but it
  should also have said it had been run. Both point the same way.