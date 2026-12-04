# Next round, 29 Nov 2026

Worked through without stopping, on `main` from `8452d0b`. Each item was committed
separately. **Nothing was pushed.** No `wip-` branch was needed: every item was finished.

## Item 1: journal safety (commit `f61d804`)

- **Backups:** every write to the journal first copies the previous version to
  `journal_backups/predictions_<timestamp>.csv` next to the file. For your real journal
  that is `data/journal_backups/`, added to `.gitignore`. The newest 30 are kept.
- **Download:** the Journal tab has "Download journal as CSV" (download only; nothing is
  sent anywhere), and a note says where the file and its backups live.
- **Integrity check (read only):** on load, the tab lists duplicate predictions (same two
  fighters in either order, fight date and model version), win chances that aren't
  numbers between 0 and 1, and winners who are neither fighter. Nothing is fixed or
  deleted.
- **Tests:** `tests/test_journal_safety.py`, 8 tests, temporary paths only. They cover a
  backup on every write, only the newest 30 kept, a corrupt journal triggering the
  warning and staying byte-identical (no backup written either), and the download
  equalling the file.
- **Chosen by me:**
  - **Where backups go:** they sit next to whichever journal file is in use, so tests'
    temporary journals get temporary backups and never touch `data/`.
  - **Bad win chances:** these pause the scoring (with a note) instead of letting it
    crash; the file is still shown and never changed.
  - **What "duplicate" means:** the journal has no id column, so a duplicate means the
    same key the app already uses to skip duplicates when saving a card.
- **Found while checking the screenshots:** the file-path caption turned the `~1` in
  short Windows paths into strikethrough (Markdown). The paths are now shown as code.

## Item 2: data freshness (commit `62be432`)

- **What shows:** the Predict tab's top and every tab's footer say "Data up to 21 Nov 2026
  (8 days ago)". After 21 days a quiet amber badge appears: "Data is more than 3 weeks
  old: newer fights are not in the ratings. Run the refresh."
- **Per fighter:** each fighter on the Predict card shows "last fought <date>" and, after
  18 months, a "long layoff: rating less certain" badge.
- **Tests:** `tests/test_freshness.py`, 9 tests, fixed dates only. They cover the day
  maths including a leap year, the 21-day threshold (21 days is not stale, 22 is), the
  18-month layoff edge, and the app showing the line on every tab.
- **Chosen by me:**
  - **Layoff reference date:** the layoff is measured from the sidebar's "Stats as of"
    date (the date the prediction is for; it defaults to today).
  - **Footer wording:** the earlier footer text is kept exactly, with the freshness line
    below it.
  - **Fights after the data's end:** none can be known, so nothing is said about them,
    as you instructed.

## Item 3: "Did you mean?" (commit `25a9d49`)

- **Name scoring:** difflib now also compares names with their words sorted, so a swapped
  first and last name ranks first even behind a common surname such as Silva. Standard
  library only.
- **Predict tab:** "Can't find a fighter? Search with typos allowed" lists up to 3 names,
  each with "Use as Fighter A / B" buttons. Nothing is picked until you click one.
- **Fight card:** each unmatched name shows "Did you mean: …?" or "No close match found".
  Those fights stay listed as "needs attention" and are never dropped.
- **Tests:** `tests/test_did_you_mean.py`, 15 tests. They cover typos, missing accents,
  swapped names (including "Silva Anderson"), a shared name offering every fighter, no
  close match (an empty list, no crash), clicking being the only way to pick, and Fight
  card fights kept.
- **Chosen by me:** typing in the Fighter A/B boxes still filters as before. The new
  search is an extra expander under them, so the existing behaviour is unchanged.

## Item 4: fighter rating history chart (commit `6ff11e3`)

- **The chart:** the Fighters tab's rating chart now shows the rating after each fight
  night, a shaded band of rating ± 1.96 × RD (Glicko's usual 95% range), and a marker
  per fight (circle = win, cross = loss, diamond = draw or no contest). It uses the same
  Altair style and colours.
- **Short records:** fighters with fewer than 3 UFC fights get a plain message instead.
- **Ratings are read, not recomputed:** the RD after a fight night isn't stored. It's
  worked out by the existing `glicko_update` from the stored pre-night values. The ratings
  that gives equal the stored ones **exactly** (difference 0 across 80 fighters), and a
  test checks this. How ratings are computed is unchanged.
- **Tests:** `tests/test_rating_chart.py`, 4 tests.
- **Checked:** at 1600 px, light and dark, for Islam Makhachev (long career) and Jonathan
  Micallef (3 fights).
- **Found while checking the screenshots:** the legend and the markers disagreed
  (open vs filled). All markers are now filled, and shape alone shows the result.
- **Worth knowing:** RDs are large (about 200), because in this Glicko setup the RD grows
  back to 350 within 5 years out, so the band is honestly wide.

## Item 5: calibration test, pre-registered (commits `d61cd62`, then `68db490`)

- **Step A:** `reports/preregistration_calibration.md` was committed on its own before any
  code was written.
  - **The candidate:** the baseline model plus one slope on its log-odds (no intercept,
    both corner orders), fitted on out-of-fold predictions from the 5 calendar years
    before each test year. Each of those years is predicted by a model trained only on
    the fights before it.
  - **The first test year:** this makes 2022 (calibrated on 2017–2021) work exactly like
    every other year, with no special case.
  - **"Better in 4 of 5 years":** a lower mean log loss in that year on the same fights.
- **Step B:** `src/calibration_test.py`, run once. No bug was found, so there was no rerun.
  - **Tests:** `tests/test_calibration_test.py`, 9 tests on synthetic data. They check
    that swapping corners swaps the output exactly, that a well-calibrated model gets a
    slope of about 1, that the slope fit recovers 0.6 and 1.5, that the calibration data
    is out-of-fold and before the test year, that there's no look-ahead, that accuracy is
    unchanged, and that it isn't a retest candidate.
- **Result: DON'T PROMOTE, a null result.** It was slightly worse: **+0.00043**, 95%
  interval **[−0.00049, +0.00147]**, better in **2 of 5** years.
- **Slopes per fold:**

  | Test year | Slope | In plain words |
  |---|---:|---|
  | 2022 | 0.900 | slightly over-confident; a 70% pick would become 68.2% |
  | 2023 | 0.935 | slightly over-confident |
  | 2024 | 0.948 | slightly over-confident |
  | 2025 | 1.083 | slightly under-confident |
  | 2026 | 1.151 | under-confident; 70% would become 72.6% |

  The direction flips, so a correction learned from the past cost a little. The model's
  raw percentages are about as well calibrated as a one-number correction can make them.
- **Honest correction:** the pre-registration says the old `temperature` candidate "has
  never been logged in experiments.csv". That's true, but it had been run once, on
  26 Nov, against the old Elo baseline: DON'T PROMOTE, −0.00074 (−0.00267 to +0.00129).
  I noted this in `reports/calibration_test.md` and left the committed pre-registration
  unchanged.
- **Not touched:** this candidate isn't in the retest list, the retest guard isn't
  bypassed, and the app and the model are unchanged.

## Item 6: docs (commit `5e6c63e`) and this report

- **README:** freshness, uncertainty ranges, "Did you mean?", journal backups, download
  and integrity check, the Fight card suggestions, the rating band, the two new
  pre-registered null results, and the new modules and reports in the project layout.
- **Methods note:** no methods-note source existed in the repository, so I wrote
  `reports/methods_note.md` as versioned source text for your doc.

## Rules 1 and 2: protected files and the journal

I hashed these with SHA-256 before starting and compared them at the end:
`models/model.joblib`, `models/bootstrap_coefs.npz`, `models/metrics.json`,
`reports/walk_forward.json`, `reports/preregistration_after_refresh.md`,
`reports/preregistration_age_by_weight_class.md`, and all 7 files in `data/raw`.
**All unchanged**, and nothing was restored.

`data/predictions.csv` (your journal) didn't exist before and doesn't exist now, and
no `data/journal_backups` folder was created. Every test used a temporary journal
path.

## Tests

- **Full local suite:** **300 passed**, 0 skipped. That is the earlier 255 plus 45 new
  (8 journal safety, 9 freshness, 15 "did you mean", 4 rating chart, 9 calibration).
- **Existing tests:** none was loosened or deleted.
- **App checks:** the app smoke test passed after every app change.
- **Screenshots:** 1600 px, in `<project folder>\..\ufc-app-screenshots\next-round`.

## What I'd do next (ranked)

1. **Start using the journal:** save predictions for the next card(s). It's now backed up
   and checked, and from 30 scored predictions the scorecard gives real verdicts.
2. **Refresh when Greco publishes past 21 Nov 2026:**
   `python src\refresh_greco.py --greco "<project folder>\..\greco-data"`.
   It also refits the uncertainty ranges.
3. **Run the pre-registered retest once:** once 300 decided fights after 21 Nov 2026 are
   in the data, run it once.
