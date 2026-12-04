# Feature round 2: damage, grappling style, matchup

Date: 2026-11-27. Code: opt-in groups `damage`, `grappling_style` and `matchup` in
`src/features.py` (`round2_features`, `group_features`). Tests:
`tests/test_feature_round_2.py`. Each run once with
`python src/evaluate.py compare <group> --min-year-wins 4`. Raw results:
`reports/compare_<group>.json`, `reports/calibration_<group>_vs_baseline.csv`.

## Rules

- **Pre-fight only:** each fight sees fights on earlier dates, so bouts on the same
  night only see what was known before that night. The tests delete, or alter
  (results, methods, stats), every fight on or after a cutoff and check that no
  earlier row changes. They also check the cutoff night itself.
- **Corner-neutral:** every input is red minus blue. Swapping the corners flips
  every difference exactly (tested).
- **Smoothing, fixed before running:** every rate is shrunk toward the all-fighter
  average with 5 fights' worth of weight:
  (own total + 5 × average per fight) / (own exposure + 5 × average exposure per fight).
  To stay pre-fight, the all-fighter average also uses earlier nights only. A
  debut fighter therefore gets the average, not a blank.
- **Missing values count as no difference:** a difference is 0 when either side
  is blank. That only happens on the first night in the data.
- **Comparison:** each candidate is the current Glicko model plus the group's
  columns, on the same walk-forward folds (2022 to Aug 2026, 2,357 fights). Paired
  bootstrap: 2,000 resamples, seed 20261126.
- **Strict rule:** PROMOTE only if the whole 95% interval is below 0 AND the
  candidate is better in at least 4 of 5 test years.

## Candidates

1. **damage**: strikes absorbed per minute, knockdowns suffered per fight,
   previous KO/TKO losses (including doctor's stoppages), and days since the last
   KO/TKO loss (capped at 1,500; no earlier KO/TKO loss = 1,500).
2. **grappling_style**: takedown attempts per 15 min, control time as a share of
   fight time, sub attempts per 15 min, and the share of landed significant
   strikes thrown at distance.
3. **matchup**: two antisymmetric interactions:
   - takedown attempts per 15 min × the opponent's takedowns conceded per 15 min;
   - strikes landed per minute × the opponent's strikes absorbed per minute.

   Each fighter gets their own version; the feature is red's minus blue's.

## Results (walk-forward log loss, lower is better)

| Test year | Fights | Glicko model | + damage | + grappling_style | + matchup |
|---|---|---|---|---|---|
| 2022 | 506 | 0.6399 | 0.6411 | 0.6403 | 0.6447 |
| 2023 | 504 | 0.6491 | 0.6495 | 0.6501 | 0.6493 |
| 2024 | 513 | 0.6388 | 0.6377 | 0.6376 | 0.6324 |
| 2025 | 513 | 0.6310 | 0.6294 | 0.6291 | 0.6282 |
| 2026 | 321 | 0.6227 | 0.6213 | 0.6255 | 0.6205 |
| **Pooled** | **2,357** | **0.6373** | **0.6369** | **0.6374** | **0.6361** |
| Pooled accuracy | | 63.68% | 63.34% | 63.85% | 62.88% |
| Pooled Brier | | 0.2235 | 0.2233 | 0.2236 | 0.2229 |

| Candidate | Difference vs Glicko model | 95% interval | Years better | Verdict |
|---|---|---|---|---|
| damage | −0.0004 | −0.0023 to +0.0014 | 3 of 5 | DON'T PROMOTE |
| grappling_style | +0.0000 | −0.0021 to +0.0024 | 2 of 5 | DON'T PROMOTE |
| matchup | −0.0012 | −0.0045 to +0.0021 | 3 of 5 | DON'T PROMOTE |

## Verdict

**None promoted.** Every interval includes 0, and no candidate is better in 4 of
5 years.

- **matchup** comes closest on pooled log loss. It is clearly worse in 2022, and
  its accuracy is 0.8 points lower.
- **damage** is a little better in the last three years but worse in 2022 and 2023.
- **grappling_style** makes no difference.

The current model, `features.csv`, the saved model and the app are unchanged.
