# Pre-registration: retest of five candidates on future fights

Date: **2026-11-29**. Written and committed before any fight after 21 Nov 2026
is in the data. No retest script exists yet and no candidate has been run on
new data. Everything below is fixed now and may not be changed after the new
fights are seen.

## Why a retest

These five candidates did not pass on the walk-forward years 2022 to Aug 2026
(2,357 fights). Those years have been used to judge them, so **they may not be
used to judge them again**:

| Candidate | How it is defined | Earlier result (2022 – Aug 2026) |
|---|---|---|
| `damage` | current model + feature group `damage` (`src/features.py`) | −0.0004 [−0.0023, +0.0014], 3 of 5 years: DON'T PROMOTE |
| `grappling_style` | current model + feature group `grappling_style` | +0.0000 [−0.0021, +0.0024], 2 of 5 years: DON'T PROMOTE |
| `matchup` | current model + feature group `matchup` | −0.0012 [−0.0045, +0.0021], 3 of 5 years: DON'T PROMOTE |
| `gradient_boosting` | `src/gradient_boosting.py` as committed (max_depth 3, learning_rate 0.05, max_iter 200, l2_regularization 1.0, random_state 20261126) | +0.0033 [−0.0002, +0.0069], 1 of 5 years: DON'T PROMOTE |
| `lean` | the current recipe (`train.make_model`, corner-neutral, no intercept, trained on both corner orderings) with only four inputs: `diff_age`, `diff_glicko`, `diff_sapm`, `diff_td_per15` | never run as a candidate; it was chosen by reading the ablation (`reports/feature_ablation.md`) on those same years, so they can't judge it either |

All the candidates use their settings as committed in `8491a0d` or earlier. The
baseline is the current Glicko model (`train.FEATURE_COLS`, `train.make_model`).

## Retest set

- **Fights dated after 21 Nov 2026 only** (21 Nov 2026 is the end of the data
  after the 29 Nov 2026 refresh). They come from later data refreshes.
- **Decided fights only:** a win for either fighter. Draws and no contests are
  left out, as in the harness. Only UFC events, as kept by `clean.py`.
- **Not allowed as a retest set:** the 181 decided fights from 15 Aug to
  21 Nov 2026, for any candidate. The current model's score on them (59.7%,
  log loss 0.6720) has already been seen.

## How it is scored

- **One frozen split, not walk-forward.** The baseline and each candidate are
  fit once, on the same rows `train.py` uses (fights with a result from
  1 Jan 2001), dated **up to and including 21 Nov 2026**, in the data as it is
  at retest time. They are not refit as new fights arrive.
- The retest fights' inputs are built by the normal pipeline: each fight only
  uses information from earlier fight nights, so later fights may use earlier
  post-21-Nov fights in their stats and ratings. The models' weights stay frozen.
- **Minimum 300 decided fights after 21 Nov 2026** before any verdict. With
  fewer, the report says **"too few fights, no verdict"**, and nothing else is
  concluded. At about 13 fights a week, 300 is likely reached around May 2027.
- **Exactly these five candidates, each run once**, on the same fights as the
  baseline.
- **Comparison:** the per-fight log loss difference (candidate − baseline),
  paired bootstrap, **2,000 resamples, seed 20261126**.
- **PROMOTE only if both:**
  1. the whole **99% interval** of the mean difference, from the 0.5th to the
     99.5th percentile of the bootstrap means, is **below 0**; and
  2. the candidate's pooled log loss on the retest set is lower than the
     baseline's.

  Anything else is DON'T PROMOTE.

## On failure

Nothing is promoted. The result is logged (a row per candidate in
`reports/experiments.csv` and a short report), and the idea is **retired**: it
is not retested again in this or a modified form.

## What is not allowed after seeing the new data

- No tuning of any candidate or of the baseline, and no new candidates added
  to this retest.
- No change to the rules above: the retest set, the 300-fight minimum, the
  frozen 21 Nov 2026 training cutoff, the 99% interval, the resample count or
  the seed.
- No rerunning a candidate and keeping the better run.
