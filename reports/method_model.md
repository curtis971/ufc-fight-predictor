# How will the fight end? (method model)

Date: 2026-11-27. Code: `src/method.py` (`python src/method.py`). Model file:
`models/method_model.joblib`; metrics: `models/method_metrics.json`.

## What it predicts

For a decided fight: **KO/TKO** (including doctor's stoppage), **Submission**
or **Decision** (all types). Draws, no contests and disqualifications are left
out. It describes how the fight ends, **not who wins**.

## Inputs (corner-neutral by construction)

- For each of the 18 pre-fight stats in `features.csv` (finish rate,
  strikes landed/absorbed per minute, striking and takedown accuracy/defense,
  knockdowns, takedowns and sub attempts per 15 min, Glicko rating, age, height,
  reach, prior fights, win rate, streak, layoff): the **sum** of the two fighters
  and the **absolute difference**. Never red minus blue, so swapping the fighters
  gives exactly the same inputs.
- How many of the two fighters have no fight minutes yet (0, 1, 2).
- Weight-class group (Women's featherweight merged into women's bantamweight;
  catch weight, open weight and the rest = Other), scheduled rounds (5 vs 3),
  title fight.
- All stats are the leakage-safe pre-fight values (each fight only sees fights
  on earlier dates). Nothing from the fight itself is used except the target.

Model: multinomial logistic regression, blanks filled with the training median,
inputs standardized, C = 1. Nothing was tuned.

## Evaluation

Same walk-forward folds as the win model: each test year 2022–2026 is predicted
by a model trained on every decided fight from 2001 up to 1 Jan of that year.
Test fights: 2,353 (class shares: KO/TKO 32.4%, Submission 18.4%, Decision 49.2%).
That is the win model's test set minus its disqualifications, which have no method class.

Baselines, refit inside every fold:

- **(a)** overall base rates of the training data;
- **(b)** base rates by weight-class group × scheduled rounds, smoothed toward
  (a) with 10 pseudo-fights per cell (so a small cell never says 0%).

Log loss is the multiclass log loss (a uniform guess scores 1.0986);
accuracy is how often the most likely class happened.

| Test year | Fights | Model log loss | (a) overall | (b) class × rounds | Model − (b) | Model acc. | (a) acc. | (b) acc. |
|---|---|---|---|---|---|---|---|---|
| 2022 | 505 | 1.0063 | 1.0404 | 1.0252 | -0.0189 | 49.7% | 46.7% | 48.7% |
| 2023 | 503 | 1.0312 | 1.0404 | 1.0464 | -0.0152 | 48.5% | 48.1% | 46.9% |
| 2024 | 511 | 0.9504 | 0.9952 | 0.9682 | -0.0178 | 54.8% | 55.0% | 55.4% |
| 2025 | 513 | 0.9711 | 1.0222 | 1.0055 | -0.0344 | 52.6% | 49.3% | 49.7% |
| 2026 | 321 | 0.9788 | 1.0425 | 1.0198 | -0.0409 | 50.5% | 45.2% | 48.9% |
| **Pooled** | 2,353 | 0.9881 | 1.0269 | 1.0123 | -0.0243 | 51.3% | 49.2% | 50.0% |

**Model − (b), pooled:** -0.0243 log loss, 95% interval
[-0.0331, -0.0155] (paired bootstrap, 2,000
resamples of 2,353 fights, seed 20261126). The model beats (b) in
**5 of 5** test years.

Rule: PROMOTE only if the whole 95% interval of (model - baseline b) log loss is below 0 AND the model has lower log loss than baseline (b) in at least 4 of 5 test years.

## Verdict: PROMOTE

The app shows the model's three probabilities and a 'goes the distance' headline on the Predict tab, and a 'Goes the distance' column on the Fight card tab.

## Calibration of "goes the distance" (pooled test fights, model)

| P(goes the distance) | Fights | Model predicted | Actually went the distance |
|---|---|---|---|
| (-0.001, 0.1] | 2 | 8.5% | 0.0% |
| (0.1, 0.2] | 19 | 17.4% | 15.8% |
| (0.2, 0.3] | 102 | 26.2% | 25.5% |
| (0.3, 0.4] | 454 | 35.9% | 37.4% |
| (0.4, 0.5] | 734 | 45.2% | 47.4% |
| (0.5, 0.6] | 629 | 54.6% | 53.1% |
| (0.6, 0.7] | 298 | 64.3% | 65.1% |
| (0.7, 0.8] | 106 | 74.4% | 72.6% |
| (0.8, 0.9] | 9 | 82.2% | 55.6% |

## Final model

Refit on all 8,372 decided fights from 2001-02-23 to 2026-08-08.
