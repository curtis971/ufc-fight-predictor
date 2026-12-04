# Overnight work, 29 Nov 2026

Unattended run on branch `main`, starting from `e045c41`. Every item was committed
separately. **Nothing was pushed.** No `overnight-wip` branch was needed: no item
had to be abandoned.

## Item 1: GitHub Actions for the tests (commit `83cd8aa`)

- **What runs where, measured honestly.** I made a fresh `git clone` of the repo into a
  temporary folder: it has only the tracked files, so no `data/raw` and no backups. The
  suite there gave **202 passed, 9 skipped** (at that point). Only the 9 data-refresh
  replays in `tests/test_refresh_data.py` need local data (`data/raw`, git-ignored).
  Everything else works from a fresh checkout, because `data/processed` and the models
  are tracked.
- **Marker.** `needs_data` is registered in `pytest.ini`, with `--strict-markers` so a
  typo fails instead of silently doing nothing. The 9 replay tests carry the marker.
  `tests/conftest.py` skips `needs_data` tests only when `CI=true`. With `CI` unset,
  everything runs as before.
  - With `data/raw` present and `CI=true`, the 9 skip for the `needs_data` reason.
  - Without `CI`, all 9 are collected and run.
- **Workflow.** `.github/workflows/tests.yml` runs on every push and pull request:
  - Python 3.15, matching `.venv`'s 3.15.2.
  - `pip install -r requirements.txt`, with the pip cache.
  - `permissions: contents: read`, and no secrets.
  - A 15-minute job timeout and a 10-minute timeout on the test step.
  - The command: `CI=true MPLBACKEND=Agg python -m pytest -q -rs`.
- **Validation.**
  - **Parsing the YAML:** no YAML parser is installed (no PyYAML, node, ruby or Perl
    YAML module), and I didn't add one. I wrote a small strict parser for the YAML subset
    the file uses (in the scratchpad, not committed). It parsed the workflow to the
    intended structure, and it rejects a tab, a bad indent and a duplicate key.
  - **Not checked:** GitHub's own workflow schema.
  - **The same command in a fresh clone of the final HEAD:** **246 passed, 9 skipped in
    about 2.3 minutes** on this machine. A GitHub runner may be slower, so expect
    roughly 3 to 5 minutes including installation.
- **README:** a short "Tests" section.
- **Chosen by me:** I didn't mark the slow real-data tests (the leakage brute-force
  checks, about 40 s here) as `needs_data`, because they do run from a fresh checkout.
  Marking them would only hide coverage.

## Item 2: age x weight class, pre-registered (commits `beb5fc2`, then `63f8e01`)

- **Step A:** `reports/preregistration_age_by_weight_class.md` was committed on its own
  before any code was written or run. It contains:
  - the question;
  - the one candidate: the current model plus `diff_age` interactions for lighter, heavy
    and other, with middle as the reference;
  - the exact division mapping, taken from the data's real names;
  - the walk-forward setup, the metric, the bootstrap (2,000 resamples, seed 20261126)
    and the strict rule;
  - the multiple-testing warning.
- **Chosen by me:**
  - **Women's Featherweight goes in "other".** The lighter group was defined as the
    women's divisions up to bantamweight, so I didn't guess where it belongs.
  - **Tournament divisions.** The early-UFC and TUF tournament names that state a
    division (for example "Ultimate Fighter 19 Middleweight Tournament") use that
    division, via the existing `normalize_weight_class`. Names without a division go to
    "other".
  - **Middle as reference.** Middle is the reference group, so the candidate adds three
    columns, not four.
- **Step B:** `src/age_by_class.py`, run once through `evaluate.compare` with no tuning.
  No bug was found, so there was no rerun.
  - **Tests:** `tests/test_age_by_class.py`, 6 tests on synthetic data. They check the
    mapping against the pre-registration file, the interaction columns, corner swaps, no
    look-ahead in the walk-forward, recovery of a planted heavier age effect, and that
    the strict rule is used.
- **Result: DON'T PROMOTE, a null result.**
  - **Log loss difference:** **−0.00013**, 95% interval **[−0.00073, +0.00050]**.
  - **Years better:** 3 of 5.
  - **Accuracy:** 63.44% to 63.67%, about 6 fights of 2,538.
  - **Meaning:** one age weight for every division is as good as separate weights,
    as far as these test years can tell.
- **Descriptive only, not part of the test:** the age weight per year of age difference
  in a fit on all 8,575 training fights, with a bootstrap 95% interval.

  | Group | Fights | Weight per year | 95% interval |
  |---|---:|---:|---|
  | lighter | 3,024 | −0.074 | −0.088 to −0.062 |
  | middle | 3,965 | −0.070 | −0.080 to −0.057 |
  | heavy | 1,473 | −0.052 | −0.073 to −0.035 |
  | other | 113 | −0.029 | −0.111 to +0.039 |

  Heavy divisions lean towards a smaller age effect, but their interval overlaps the
  middle group's. Treat it as a pattern, not a finding.
- **Outputs:** `reports/age_by_weight_class.md`, one row in `reports/experiments.csv`,
  and `compare_` / `calibration_` files. The app and the saved model are unchanged.

## Item 3: data sanity report (commit `bf7774d`)

- **What it checks:** `src/data_checks.py` reads only. It runs on `data/raw` and on the
  latest adapted Greco folder (`greco-adapted-2026-11-29`). It looks for duplicates, the
  same fighter on both sides, impossible heights, reaches, ages and rounds, future dates,
  possible spelling variants, and winners who aren't in the fight.
- **Outputs:** the report is `reports/data_checks.md`, with counts and up to 10 examples
  per issue. The tests are `tests/test_data_checks.py`, 18 tests: each check catches a
  problem planted in synthetic data, a clean dataset has no findings, and the input files
  are never changed.
- **Findings.** Raw and adapted data agree: **3 flagged fights, 0 of them walk-forward
  test fights, so the headline can't change.** There was nothing to recompute.
  - **Sakuraba vs Silveira (1997):** a genuine same-night rematch, not a duplicate.
  - **Two non-UFC fighter records look wrong:** a date of birth that makes Angelo Antonio
    4.6 years old, and a 4'7" height for Rose Conceicao. The model uses neither.
  - **Name pairs:** the 6 same-name pairs and Erick / Erik Silva look like different
    people.
- **Chosen by me, after a first look** (this is a sanity report, not a pre-registered
  test):
  - **A bug in my own check:** it counted "1 Rnd + 2OT" as two rounds instead of three.
    Fixed.
  - **Round 6:** allowed in unlimited-round formats (PRIDE).
  - **Age bound:** lowered from 18 to 16, because Raul Rosas Jr. really fought at 17.

## Item 4: harder to misuse (commit `fb6da93`)

I reviewed `src/refresh_greco.py` and `src/retest_after_refresh.py`. I found three real
gaps and guarded each; no pre-registered rule changed.

1. **Silent drift.** The retest would quietly test different models if the baseline or a
   candidate changed before it ran. It now checks a frozen copy of their definitions and
   stops if any differ, including in the dry run. The frozen items are `FEATURE_COLS`,
   the model recipe, the three feature groups' columns and constants, the gradient
   boosting settings and the lean columns. I checked they are unchanged since `8491a0d`.
2. **Peeking.** After a refresh past 21 Nov 2026, `evaluate.py compare damage` (or any of
   the five, or combinations like `damage+matchup`) would score the candidate on retest
   fights before the retest. The command line now refuses until the retest has been
   logged.
3. **A second run after a partial one.** A crash between writing the retest report and
   logging its rows would have allowed a second run. An existing report now counts as a
   run.

- **Tests:** `tests/test_retest_guards.py`, 20 tests on synthetic data and temporary
  paths.
- **`refresh_greco.py`:** no real gap, unchanged. It stops at every failing step and only
  ever runs the retest's dry run.
- **Retest:** only its existing dry run was run on the real data. It stopped correctly
  ("The data ends on 21 Nov 2026, not after 21 Nov 2026").

## Rule 1: protected files

I hashed these with SHA-256 before starting and compared them at the end:
`models/model.joblib`, `models/bootstrap_coefs.npz`, `models/metrics.json`,
`reports/walk_forward.json`, `reports/walk_forward_predictions.csv`,
`reports/preregistration_after_refresh.md`, and all 7 files in `data/raw`.
**All unchanged.** Nothing was restored.

`reports/metrics.json` (named in the instructions; the real file is `models/metrics.json`)
and `data/predictions.csv` (your journal) didn't exist before and don't exist now. No
test read or wrote your journal.

## Tests

- **Full local suite, `CI` unset:** **255 passed**, 0 skipped. That is the earlier 211
  plus 44 new: 6 age x weight class, 18 data checks, 20 retest guards. No existing test
  was loosened or deleted.
- **The CI command on a fresh clone:** 246 passed, 9 skipped.

## What I'd do next (ranked)

1. **Push, and watch the first GitHub Actions run.** It confirms Python 3.15 and the
   pinned packages install on Linux. That is the one thing I couldn't check from here.
2. **Wait for the retest.** Once a refresh brings in at least 300 decided fights after
   21 Nov 2026 (likely around May 2027), run `python src/retest_after_refresh.py` once.
3. **Fix the two wrong fighter records at the source.** Angelo Antonio's date of birth
   and Rose Conceicao's height are only in non-UFC fights, so this is housekeeping; it
   doesn't help predictions.
