# Pre-registration: does age matter differently by weight class?

Date: **2026-11-29**. Written and committed before the candidate below was built or
run. Everything here is fixed now; nothing is changed after seeing the result.

## The question

The ablation (`reports/feature_ablation.md`) found that age is one of the two inputs
that carry the model. Does the age difference between two fighters matter more, or
less, in some weight-class groups than in others (for example, do heavier or lighter
divisions age differently)? If so, letting the model give age a separate weight per
group should predict fights better than one weight for every division.

## The one candidate

**`age_by_weight_class`** = the current model (train.py's `FEATURE_COLS` and
`make_model`: corner-neutral logistic regression, no intercept, unknown differences
filled with 0, scaling only, C = 1) **plus three interaction columns**:

- `diff_age_x_lighter` = `diff_age` if the fight is in the lighter group, else 0
- `diff_age_x_heavy` = `diff_age` if the fight is in the heavy group, else 0
- `diff_age_x_other` = `diff_age` if the fight is in the other group, else 0

The middle group is the reference: its age weight is the existing `diff_age` weight,
and each group's age weight is `diff_age`'s plus its own interaction. Swapping the
corners negates `diff_age` and so every interaction column, and the group doesn't
change, so the candidate stays corner-neutral. An unknown `diff_age` gives unknown
interactions, filled with 0 like every other input.

### Weight-class groups (exact mapping)

The group comes from the fight's own division (known when the bout is booked), in
the `weight_class` column of `data/processed/features.csv`. That column is
`features.normalize_weight_class` of the raw UFCStats name: it keeps the division a
name states (for example "Ultimate Fighter 19 Middleweight Tournament" becomes
Middleweight, "Road to 4 Featherweight Tournament" becomes Featherweight) and maps
anything without a named division to "Other".

| Group | Divisions (exact `weight_class` values) |
|---|---|
| lighter | Flyweight, Bantamweight, Featherweight, Women's Strawweight, Women's Flyweight, Women's Bantamweight |
| middle | Lightweight, Welterweight, Middleweight |
| heavy | Light Heavyweight, Heavyweight |
| other | Other, Women's Featherweight, and any value not listed above (including blank) |

"Other" covers every raw name without a division: "Open Weight", "Catch Weight",
"Superfight", "Super Heavyweight", and the early numbered tournaments ("1 Tournament",
"Ultimate Ultimate '95 Tournament", ...). Nothing is guessed. Women's Featherweight is
in "other" because the lighter group was defined as the women's divisions up to
bantamweight.

Fights per group (rows the model is trained on, data to 21 Nov 2026): lighter
3,024, middle 3,965, heavy 1,473, other 113 (8,575 in all). In the five test years
2022-2026: lighter 1,175, middle 954, heavy 356, other 53 (2,538 in all).

## Test

- **Walk-forward**, exactly as `src/evaluate.py`: test years 2022, 2023, 2024, 2025
  and 2026 (to 21 Nov); each year predicted by a model trained only on fights before
  1 January of that year, refitted per fold, every training fight used in both corner
  orders. 2,538 test fights. The baseline is the current model on the same fights.
- **Metric:** log loss (lower is better). Accuracy and Brier score are shown too.
- **Comparison:** paired bootstrap of the per-fight log loss difference
  (candidate − baseline), **2,000 resamples, seed 20261126**, 95% percentile interval.
- **PROMOTE only if both:** the whole 95% interval is below 0, **and** the candidate
  has lower log loss than the baseline in **at least 4 of the 5** test years. Anything
  else is DON'T PROMOTE. Nothing is promoted automatically: the app and the saved
  model are not changed whatever the result.
- **Run once.** No tuning, no other grouping, no second run with other settings. If
  a bug is found, it is fixed and the run repeated, and the report says so.
- The data ends on 21 Nov 2026; fights after it (the pre-registered retest set in
  `reports/preregistration_after_refresh.md`) are not in the data and are not used.

## Warning: multiple testing

The five test years are the same years used to judge every earlier experiment
(rating variants, feature groups, gradient boosting, the ablation). With that many
comparisons on the same fights, one can pass by chance. **Even a PROMOTE here would
only mean "worth retesting on fresh fights", never "proven".**

## Also reported (descriptive only, not part of the test)

- The size of the age effect in each group in a fit on all 8,575 training fights:
  the age weight per year of age difference (log-odds) and as an odds multiplier for
  being 5 years younger, with a 95% percentile interval from 200 bootstrap resamples
  of those fights (seed 20261126).
- The number of fights in each group (above).
