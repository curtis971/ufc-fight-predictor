# Where does the model go wrong? (descriptive only)

> **Descriptive only. Slicing the same test fights many ways will produce some striking numbers by chance, so nothing here is a finding until it is pre-registered and retested on new fights.**

The 2,538 walk-forward test fights (2022 to 21 Nov 2026) from `reports/walk_forward_predictions.csv`, sliced six ways. Code: `src/error_analysis.py` (reads the predictions, `data/processed/features.csv` and `fights.csv`; writes only this report and `error_analysis.csv`).

- **Accuracy:** how often the favourite won. A fight at exactly 50% has no favourite and counts half, so the overall figure can differ by a hair from the headline accuracy in `walk_forward.json`, which scores that fight as a whole pick (right or wrong).
- **Log loss:** lower is better; a coin flip scores 0.693.
- **Intervals:** 95% bootstrap intervals (2,000 resamples within each group, seed 20261129).
- **Small groups:** a group with fewer than 100 fights is marked "too few to say".

| Slice | Group | Fights | Accuracy (95% interval) | Log loss (95% interval) |
|---|---|---:|---:|---:|
| All test fights | all | 2,538 | 63.5% (61.6%–65.3%) | 0.640 (0.630–0.650) |
| Weight class group | lighter | 1,175 | 62.8% (60.1%–65.4%) | 0.637 (0.622–0.650) |
| Weight class group | middle | 954 | 65.3% (62.3%–68.2%) | 0.637 (0.622–0.654) |
| Weight class group | heavy | 356 | 61.1% (55.8%–65.7%) | 0.654 (0.627–0.683) |
| Weight class group | other | 53 | too few to say | too few to say |
| Experience (fewer fights) | 0-2 | 1,116 | 61.1% (58.2%–63.9%) | 0.650 (0.634–0.666) |
| Experience (fewer fights) | 3-5 | 609 | 66.5% (62.6%–70.3%) | 0.622 (0.600–0.644) |
| Experience (fewer fights) | 6+ | 813 | 64.5% (61.0%–67.7%) | 0.639 (0.623–0.655) |
| Layoff (longer of the two) | under 6 months | 772 | 64.0% (60.4%–67.5%) | 0.644 (0.625–0.662) |
| Layoff (longer of the two) | 6-18 months | 1,512 | 63.6% (61.2%–65.9%) | 0.640 (0.627–0.654) |
| Layoff (longer of the two) | over 18 months | 186 | 66.7% (59.7%–73.7%) | 0.595 (0.558–0.633) |
| Layoff (longer of the two) | both debuting | 68 | too few to say | too few to say |
| Title fight | title fight | 105 | 61.0% (51.4%–70.5%) | 0.661 (0.613–0.712) |
| Title fight | other fight | 2,433 | 63.6% (61.6%–65.4%) | 0.639 (0.628–0.649) |
| How it ended | finish | 1,308 | 64.6% (62.0%–67.2%) | 0.629 (0.616–0.643) |
| How it ended | decision | 1,230 | 62.2% (59.6%–65.0%) | 0.651 (0.635–0.665) |
| Year | 2022 | 506 | 64.0% (60.1%–68.2%) | 0.640 (0.619–0.660) |
| Year | 2023 | 504 | 59.3% (55.0%–63.9%) | 0.649 (0.628–0.671) |
| Year | 2024 | 513 | 63.9% (59.8%–68.0%) | 0.639 (0.619–0.660) |
| Year | 2025 | 513 | 66.1% (62.0%–70.0%) | 0.631 (0.609–0.655) |
| Year | 2026 | 502 | 63.8% (59.7%–68.1%) | 0.640 (0.616–0.667) |

## How the slices are made

- **Weight class group:** the same groups as the age x weight class test (lighter = Fly-, Bantam-, Featherweight and the three women's divisions below featherweight; middle = Light-, Welter-, Middleweight; heavy = Light Heavyweight and Heavyweight; other = catch weight, Women's Featherweight and anything else).
- **Experience (fewer fights):** UFC fights before this one of the less experienced fighter.
- **Layoff (longer of the two):** the longer of the two fighters' gaps since their last UFC fight (6 months = 183 days, 18 months = 548 days). A debut has no gap and is ignored; "both debuting" = neither had one.
- **How it ended:** decision (unanimous, split, majority) or finish (KO/TKO, submission, doctor stoppage, and the 4 DQs). This is only known after the fight, so it describes outcomes rather than anything the model could use.

## What the intervals support

- **Weight class group:** the log loss intervals overlap: no clear difference between groups.
- **Experience (fewer fights):** the log loss intervals overlap: no clear difference between groups.
- **Layoff (longer of the two):** the log loss intervals overlap: no clear difference between groups.
- **Title fight:** the log loss intervals overlap: no clear difference between groups.
- **How it ended:** the log loss intervals overlap: no clear difference between groups.
- **Year:** the log loss intervals overlap: no clear difference between groups.

Comparing every pair of groups in six slices is many comparisons, so even a clear-looking gap can be chance. Treat any of these only as an idea for a pre-registered test.
