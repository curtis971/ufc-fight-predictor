# Age x weight class (pre-registered)

Rules: `reports/preregistration_age_by_weight_class.md` (committed before this run). Code: `src/age_by_class.py`. Run once.

## Walk-forward result

| | Fights | Accuracy | Log loss | Brier |
|---|---:|---:|---:|---:|
| Current model (baseline) | 2,538 | 63.44% | 0.6398 | 0.2245 |
| age_by_weight_class | 2,538 | 63.67% | 0.6396 | 0.2245 |

| Test year | Fights | Baseline log loss | Candidate log loss | Candidate better |
|---|---:|---:|---:|---|
| 2022 | 506 | 0.6399 | 0.6407 | no |
| 2023 | 504 | 0.6491 | 0.6496 | no |
| 2024 | 513 | 0.6388 | 0.6384 | yes |
| 2025 | 513 | 0.6310 | 0.6301 | yes |
| 2026 | 502 | 0.6402 | 0.6395 | yes |

Log loss difference (candidate − baseline, negative = candidate better): **-0.00013**, 95% interval **[-0.00073, +0.00050]** (paired bootstrap, 2,000 resamples, seed 20261126). Better in **3 of 5** test years.

Rule: PROMOTE only if the whole 95% interval of (candidate - baseline) log loss is below 0 AND the candidate has lower log loss in at least 4 of 5 test years.

**Verdict: DON'T PROMOTE.**

This is a **null result**: a separate age weight per weight-class group did not clearly predict better than one age weight for all divisions. That is a useful finding: the model's single age input already captures what these test years can show.

## Age effect per group (descriptive only, not part of the test)

Fit on all 8,575 training fights (data to 21 Nov 2026). Weight = change in log-odds per year of age difference (negative = the older fighter is less likely to win). 95% interval from 200 bootstrap resamples (seed 20261126). Odds multiplier = how the odds change for being 5 years younger.

| Group | Fights | Age weight / year | 95% interval | Odds × for 5 years younger |
|---|---:|---:|---|---:|
| lighter | 3,024 | -0.0741 | -0.0882 to -0.0625 | 1.45 |
| middle | 3,965 | -0.0699 | -0.0804 to -0.0568 | 1.42 |
| heavy | 1,473 | -0.0523 | -0.0728 to -0.0349 | 1.30 |
| other | 113 | -0.0292 | -0.1114 to +0.0393 | 1.16 |

Groups: lighter = Flyweight, Bantamweight, Featherweight, Women's Strawweight, Women's Flyweight, Women's Bantamweight; middle = Lightweight, Welterweight, Middleweight; heavy = Light Heavyweight, Heavyweight; other = Other (no named division) and Women's Featherweight.

The app and the saved model are unchanged.

<!-- The reading below was written by hand after the single run; rerunning the script would overwrite this file. -->

## Reading

- **Null result.** The candidate's log loss is 0.00013 lower on average, but the 95% interval runs from
  -0.00073 to +0.00050, so it could easily be no gain at all, and it was better in only 3 of 5 years.
  Accuracy rose from 63.44% to 63.67% (about 6 fights of 2,538), which is within noise.
- **Descriptive:** in the heavy group each year of age difference counts for less (-0.052 per year,
  odds x1.30 for 5 years younger) than in the lighter (-0.074, x1.45) and middle (-0.070, x1.42)
  groups. The heavy group's interval overlaps the middle group's, and none of this is part of the
  test: it is a pattern to keep in mind, not a finding. The "other" group (113 fights) is too small
  to say anything.