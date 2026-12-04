# Work round, 30 Nov 2026

Worked unattended on `main` from `39a7670`. Each item is a separate commit. **Nothing was
pushed.** No `wip-` branch was needed: every item was finished. There was no new model test
in this round: nothing was fitted, compared or promoted.

| Item | Commit | Tests added |
|---|---|---:|
| 1. Event mode | `fcc34b1` | 9 (`tests/test_event_mode.py`) |
| 2. Results helper | `5716925` | 15 (`tests/test_results_helper.py`) |
| 3. Event report | `fa3ac7f` | 6 (`tests/test_event_report.py`) |
| 4. Error analysis | `ebb0721` | 7 (`tests/test_error_analysis.py`) |
| 5. Speed and start-up checks | `9746864` | 9 (`tests/test_app_checks.py`) |
| 6. Code health | `7b1e893` | none |
| 7. README and this report | the last commit | none |

## Item 1: event mode (commit `fcc34b1`)

- **One card table:** in the order you pasted (a toggle still gives strongest first),
  with win chances, likely range, tier and flags.
- **Flags say why:** "less reliable" now says why, as "little data" (a fighter has fewer
  than 3 UFC fights) and/or "layoff over a year". A "Flags in full" list under the table
  shows every flag in full.
- **Save all to journal:**
  - It saves every fight in the table with the fight date and skips duplicates (same two
    fighters, fight date and model version).
  - It keeps the existing "Saved n …; skipped m …" line and then lists each fight saved
    and each one skipped.
  - Nothing is written for an empty card, or when every fight is a duplicate (not even a
    backup).
- **Journal tab:** a "Waiting for a result: n of N" count at the top, with the pending
  fights grouped by event date in expanders.
- **Tests:**
  - no duplicates on a second save;
  - unresolved names never saved, and no save button appears;
  - an empty card writes nothing;
  - the pending count and grouping are right;
  - the flag wording is the same in either corner order;
  - an app run checks card order, the save confirmation and the Journal count.
- **Chosen by me:**
  - **Predictions wait until every name is settled.** That is the existing behaviour (an
    existing test checks that exact warning). Unresolved names can therefore never reach
    the table or the journal: the safer option.
  - **Columns kept, not dropped.** The table can't fit 10 columns, so "Pick" and "Goes the
    distance" moved behind a "Show all columns" toggle. The data, the CSV and the existing
    test still have every column.
  - **Layoff flag uses 365 days.** It is the app's existing "less reliable" rule; the
    18-month layoff badge on the Predict card is unchanged.
  - **Optional event name box** for the report title.
- **Didn't fully work:**
  - **At 1100 px**, the card table still scrolls sideways: 8 columns don't fit in about
    640 px beside the sidebar. The "Flags in full" list and the save confirmation show
    everything in wrapping text.
  - **At 1366 px**, the Flags cell of a fight with two flags is cut. The list below
    covers it.
  - **Journal table at 1100 px:** the table of all saved predictions (unchanged this
    round) also scrolls sideways at 1100 px.

## Item 2: results helper (commit `5716925`)

- **Check for results** (Journal tab) looks each waiting prediction up in the current data:
  - the same two fighters, by exact name (case, accents and spacing ignored);
  - within 3 days of the saved fight date.
- **It proposes:**
  - the winner, recorded with the journal's own spelling;
  - or "draw / no contest", with the data's wording ("Draw (Decision - Split)",
    "No contest (Overturned)").
- **It writes nothing.** Each proposal is one checkbox row, all unticked. **Write ticked
  results (n)** writes only the ticked rows, in one save after the usual backup. Before
  writing, it re-checks that each row is still waiting and still holds the same two
  fighters.
- **Not matched stays waiting.** A name not in the data, two matching fights, or no fight
  yet (with "refresh the data after the event") stays waiting, with the reason in "Still
  waiting".
- **Tests:**
  - an exact match proposes the right winner in either corner order;
  - 3 days matches, 4 or 5 days doesn't;
  - a rematch months apart picks the right meeting;
  - draws and no contests are proposed as such;
  - nothing is written by checking or by ticking, only after confirming, and only the
    ticked row;
  - stale or wrong rows are refused.
- **Chosen by me:** the table is a column of checkbox rows, not a grid. In the 1100 px
  screenshot the grid cut off the "Result in data" column, which is the one you need to
  judge each row. The rows wrap and are never clipped. A new set of ticks starts for each
  check, so old ticks can't carry over to a new list.

## Item 3: shareable event report (commit `fa3ac7f`)

- **Download event report** (Fight card tab) gives one HTML file with:
  - the event name and date, and the data's date;
  - the card (win chances, likely range, tier, flags);
  - a paragraph on what the tiers mean, with walk-forward accuracy per tier and a sentence
    worked out from those numbers ("Even a strong pick lost 26% of the time, and a
    coin-flip pick was right 54% …");
  - the tier table and the honest note.
- **Self-contained:** inline CSS only (no links, fonts, images or scripts), and a print
  stylesheet for A4.
- **Checked:** at 1600 and 1100 px, and printed to PDF: it fits one A4 page. Demo files
  are in the screenshots folder: `item3_event_report_demo.html` and
  `item3_event_report_A4.pdf`.
- **Numbers:** they come only from `reports/walk_forward.json` and
  `reports/walk_forward_predictions.csv`, read only.
- **Tests:**
  - no `http`, `src=`, `href=` or `<script`;
  - every fight appears, and names are HTML-escaped;
  - the tier numbers equal those computed from the predictions file;
  - the note is there;
  - it still works without the predictions file;
  - the app offers the download.

## Item 4: where the model goes wrong (commit `ebb0721`), descriptive only

- **The script:** `src/error_analysis.py` reads `reports/walk_forward_predictions.csv`.
  For grouping only, it also reads `data/processed/features.csv` and `fights.csv`. All
  three are read only.
- **Outputs:** `reports/error_analysis.md` and `.csv`.
- **The app:** "Where it is weaker (descriptive only)" on "How good is the model?" shows
  the table and the warning.
- **Result: no slice shows a clear difference.** Within every slice, every pair of groups'
  log loss intervals overlaps. The largest-looking gaps:
  - fights where the longer layoff is over 18 months: log loss 0.595 (0.558–0.633), 186
    fights;
  - 2023: accuracy 59.3% (55.0–63.9%);
  - fighters with 0–2 UFC fights: 61.1%.

  All of these are inside the noise. Too few to say: the "other" weight group (53 fights)
  and "both debuting" (68).
- **Tests:**
  - groups are counted correctly and each slice covers every fight once;
  - groups under 100 are flagged and kept out of the readings;
  - the bootstrap is reproducible with the seed;
  - readings only claim non-overlapping intervals;
  - the report has the warning;
  - the app shows the table.
- **Chosen by me:**
  - **Weight groups** are the ones the age × weight class test used.
  - **"Layoff of either fighter"** is the longer of the two gaps. A debut has no gap;
    "both debuting" is its own group.
  - **Finish** includes doctor stoppages and the 4 DQs.
  - **Each group's bootstrap** uses its own generator with seed 20261129.
  - **Overall accuracy** is 63.5% against the 63.44% headline, because the one fight at
    exactly 50% counts half here. The report says so.
- **Found in the 1100 px screenshots and fixed (look only):**
  - The existing tier table now sits above the calibration chart; beside it, the table
    scrolled sideways.
  - The chart's axis titles are shorter; they were cut off at every width.

## Item 5: speed and start-up checks (commit `9746864`)

**Measured** with the pre-change commit in a temporary git worktree. The before and after
runs alternated, and each number is a median.

| | Before | After |
|---|---:|---:|
| Cold start to first prediction (AppTest, 5 runs) | 4.71 s | **3.62 s** |
| … of which: streamlit import | about 0.7 s | about 0.8 s |
| … of which: data, model, sidebar (before the tabs) | 2.97 s | 2.50 s |
| First render: Predict tab | 0.11 s | 0.12 s |
| First render: Fight card tab (empty) | 0.01 s | 0.01 s |
| First render: Fighters tab | 0.68 s | **0.09 s** |
| First render: Journal tab (empty) | 0.00 s | 0.00 s |
| First render: How good is the model? | 0.07 s | 0.07 s |
| Warm rerun (any click) | 0.25 s | 0.25 s |
| Pasting the 5-fight example card | 0.42 s | 0.40 s |
| Real browser: server start | 1.75 s | 1.79 s |
| Real browser: page open to first prediction (3 runs) | 4.97 s | 4.14 s |
| Real browser: page open to all tabs rendered (3 runs) | 6.41 s | 5.36 s |

Streamlit renders every tab in the same run, so switching tabs in the browser takes 0.01 to
0.09 s.

**The slowest three things, and what was done:**

1. **Glicko ratings computed twice** on a cold start (about 1.1 s each): once for the
   roster's stats, once for the Fighters tab's rating history, on exactly the same fights.
   They are now computed once per "Stats as of" date and shared.
   `features.current_stats` and `fight_card.roster` accept the already-computed ratings.
   How ratings are computed is unchanged.
2. **The error analysis import:** `src/error_analysis.py` imported the whole evaluation
   harness at start-up (about 0.35 s, added in item 4). That import now happens only when
   the analysis runs.
3. **Head-to-head tables** were rebuilt on every rerun; they are now cached per matchup
   and date.

The real bottleneck, `glicko_ratings` itself (pandas indexing inside its loop), was **not**
touched: changing how ratings are computed is out of bounds.

**Proof that no output changed:** the real app was run for 50 random matchups (seeded) and
recorded on the Predict tab (both win chances, ranges, captions, head-to-head tables, tale
of the tape), and as one 50-fight card table with every column. Before, after the
speed-ups, and after the loader changes below, the files are **byte-identical** (SHA-256
`26d1e883…` for the card, `6d01b49d…` for the Predict tab). A second "before" run was
identical too, so the recording is deterministic.

**Start-up checks:**
- **Missing files.** If any of `data/processed/fights.csv`, `fighters.csv`,
  `models/model.joblib`, `models/metrics.json` or `reports/walk_forward.json` is missing,
  the app shows one plain message and stops before any tab exists (top level, not inside
  a tab). The message lists each file, gives the `git checkout -- …` that restores the
  committed copies, and lists the rebuild commands in order.
- **Unreadable files** get the same kind of message.
- **Out of date.** A model or headline older than the data gets a warning naming the
  command, and the app keeps working.
- **Error text** is shown as code, so a `~` path can't become strikethrough.
- **Testing:** `UFC_DATA_ROOT` points the app at another folder, and the tests use an
  empty one, an unreadable model and a complete copy. Each file loader is now cached per
  folder.

## Item 6: code health (commit `7b1e893`)

- **No lint tools are installed** (no ruff, flake8, pyflakes, pylint or vulture), and none
  were installed. I used a standard-library AST check instead, plus `compileall`.
- **Unused imports, fixed:**
  - `numpy` in `src/elo_variants.py`;
  - `pytest` in `tests/test_age_by_class.py`, `tests/test_error_analysis.py` and
    `tests/test_journal_scorecard.py` (they use fixtures, not the module).

  The affected tests pass.
- **Dead functions:** none. Every top-level function is referenced somewhere.
- **Very long functions** (listed, not changed):

  | Function | Lines |
  |---|---:|
  | `app.py` `predict_tab_body` | 152 |
  | `src/adapt_greco.py` `convert` | 82 |
  | `app.py` `fighters_tab_body` | 81 |
  | `src/refresh_data.py` `run_checks` | 76 |
  | `src/refresh_data.py` `refresh` | 75 |
  | `src/method.py` `write_report` | 71 |
  | `src/train.py` `main` | 68 |
  | `src/refresh_greco.py` `refresh_greco` | 65 |

- **Fresh clone check:** I cloned this repository (at item 5's commit) into a temporary
  folder and followed the README exactly. Installing took 232 s, and with `CI=true` the
  tests gave **337 passed, 9 skipped** (the `needs_data` tests). No journal was created.
  The README's setup steps are correct, and its clone URL matches `origin`, so there was
  nothing to fix. The one outdated line ("sorted by confidence") changed because of item
  1 and is updated in item 7.

## Item 7: README and this report

The README covers the event workflow, the results helper, the event report, the error
analysis, the start-up checks and the new modules.

## Rules 1 and 2: protected files and the journal

I hashed these with SHA-256 before starting and again at the end:
- `models/model.joblib`, `models/bootstrap_coefs.npz` and `models/metrics.json`;
- `reports/walk_forward.json` and the three `reports/preregistration_*.md`;
- the 7 files in `data/raw`.

**All 14 are unchanged**, and nothing was restored. `data/predictions.csv` (your journal)
and `data/journal_backups` didn't exist before and don't exist now. Every test, timing run
and screenshot used a temporary journal path. `src/retest_after_refresh.py` was not run,
and the retest guard is untouched.

## Tests

- **Full local suite, run once at the end:** **346 passed**, 0 skipped. That is the
  earlier 300 plus the 46 new (9 + 15 + 6 + 7 + 9).
- **Existing tests:** none was weakened or deleted. Three lost only an unused
  `import pytest`.
- **App checks:** the smoke tests ran after every app change.
- **Screenshots:** at 1600, 1366 and 1100 px, in
  `<project folder>\..\ufc-app-screenshots\work-round`.

## What I'd do next (ranked)

1. **Use event mode on the next card:** paste it, save it, then use "Check for results"
   after the refresh. From 30 scored predictions, the Journal's scorecard starts giving
   real verdicts.
2. **Refresh when Greco publishes past 21 Nov 2026:**
   `python src\refresh_greco.py --greco "<project folder>\..\greco-data"`. Then
   run `python src\error_analysis.py` so the "weaker" table includes the new fights.
3. **Pre-register one slice at most, if any:** nothing separated in this round. If you
   want to test one, the long-layoff group is the only one worth a pre-registration, and
   only on fights after 21 Nov 2026.
