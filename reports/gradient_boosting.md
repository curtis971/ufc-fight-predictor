# Gradient boosting candidate

Date: 2026-11-27. Code: `src/gradient_boosting.py`; run with
`python src/evaluate.py compare gradient_boosting`. Raw results:
`reports/compare_gradient_boosting.json`, `reports/calibration_gradient_boosting_vs_baseline.csv`.

## Setup

- Same inputs as the current Glicko model (train.py's features, red-minus-blue
  differences) and the same walk-forward folds: 2022 to Aug 2026, 2,357 fights.
- scikit-learn `HistGradientBoostingClassifier` with settings fixed before the run:
  max_depth 3, learning_rate 0.05, max_iter 200, l2_regularization 1.0,
  random_state 20261126. Blank differences are left blank; the classifier handles
  them itself. Run once, nothing tuned.
- Corner-neutral: trained on both corner orderings of every fight. Its prediction is
  the average of p(red wins) on the normal ordering and 1 − p(red wins) on the
  swapped one, so swapping corners swaps the probabilities exactly
  (`tests/test_gradient_boosting.py`).
- Strict rule: PROMOTE only if the whole 95% interval of (candidate − baseline) log
  loss is below 0 AND the candidate is better in at least 4 of 5 test years.

## Results (walk-forward log loss, lower is better)

| Test year | Fights | Glicko model | Gradient boosting | Difference |
|---|---|---|---|---|
| 2022 | 506 | 0.6399 | 0.6473 | +0.0074 |
| 2023 | 504 | 0.6491 | 0.6501 | +0.0010 |
| 2024 | 513 | 0.6388 | 0.6433 | +0.0045 |
| 2025 | 513 | 0.6310 | 0.6339 | +0.0029 |
| 2026 | 321 | 0.6227 | 0.6221 | −0.0006 |
| **Pooled** | **2,357** | **0.6373** | **0.6407** | **+0.0033** |

Pooled accuracy: 63.68% (Glicko model) vs 63.60%; Brier 0.2235 vs 0.2248.

Paired bootstrap (2,000 resamples, seed 20261126): difference **+0.0033**, 95%
interval **−0.0002 to +0.0069**. Better in **1 of 5** test years (2026 only).

## Verdict: DON'T PROMOTE

The interval is not below 0 and it wins 1 of 5 years, so it fails both parts of
the rule. If anything it is slightly worse than the logistic regression. Its
predictions are also squeezed toward 50% more: only 24 of 4,714 predictions (both corners)
are above 80% or below 20%, against 112 for the current model. The current model,
the app and every saved file are unchanged.
