# Steps round, 30 Nov 2026

Worked unattended on `main` from `492f4cb`. Each item is a separate commit. **Nothing was
pushed.** No `wip-` branch was needed: every item was finished. There was no new model test
this round: nothing was fitted, compared or promoted.

| Item | Commit | Tests added |
|---|---|---:|
| 1. One-click launchers | `4cb489a` | 6 (`tests/test_launchers.py`) |
| 2. No sideways scrolling | `55b8147` | 2 (in `tests/test_event_mode.py`) |
| 3. What to expect from this card | `4d43a9b` | 15 (`tests/test_card_outlook.py`) |
| 4. Why for each fight | `d25dd00` | 15 (`tests/test_card_why.py`) |
| 5. Journal over time | `878cee8` | 6 (`tests/test_journal_over_time.py`) |
| 6. Plain-English guide | `b1dd9d9` | none |
| 7. Accessibility | `f070f55` | 5 (`tests/test_accessibility.py`) |
| 8. README and this report | the last commit | none |

## Item 1: one-click launchers (commit `4cb489a`)

- **`start_app.bat`:**
  - goes to its own folder, activates `.venv` and runs `streamlit run app.py`;
  - without `.venv`, it prints one line saying exactly how to create it, then pauses.
- **`start_app_test_journal.bat`:**
  - first prints a framed "TEST MODE: predictions go to test-journal.csv, not your real
    journal";
  - then sets `UFC_JOURNAL_PATH` and starts the app.
- **The app's banner:** whenever `UFC_JOURNAL_PATH` points anywhere but the real
  journal, an amber banner at the top says "Test journal in use: nothing here goes into
  your real journal". It also shows the path, in code formatting.
- **Line endings:** `.gitattributes` keeps `*.bat` at Windows line endings.
- **README:** explains how to right-click a launcher and choose Send to > Desktop
  (create shortcut).
- **Checked for real:** `start_app.bat` started the Streamlit server (on a spare port,
  with a temporary journal), and I stopped it again.
- **Tests:**
  - line endings and steps;
  - the missing-`.venv` line and the TEST MODE line, from temporary copies with
    `USERPROFILE` redirected, so nothing was created in your Documents folder;
  - the banner with the variable set and unset (unset only reads the real journal
    path, which doesn't exist).
- **Chosen by me:** the test journal is `Documents\UFC test journal\test-journal.csv`,
  in its own subfolder. Journal backups go next to the journal file, so a file directly
  in Documents would have put a `journal_backups` folder straight into Documents. The
  launcher creates the subfolder when you first use it. No shortcuts were created and
  nothing outside the repository was touched.

## Item 2: no sideways scrolling at 1100 px (commit `55b8147`)

- **Fight card:** the default view is a compact table: #, Fight ("A vs B"), "A / B" win
  chances (rounded so the pair adds to 100), likely range, tier and flags. Nothing
  scrolls sideways at 1100 px.
- **Show all columns:** an expander holds the full table, with every column exactly as
  before and as in the CSV.
- **Journal:** the save time and model version are hidden behind a "Show all columns"
  toggle.
- **Checked:** at 1600, 1366 and 1100 px, in light and dark.
- **Chosen by me:** "Show all columns" on the card is now an expander, not a toggle.
  Existing tests find the full table by its "Pick" column and check it has exactly the
  card columns. With the full table always rendered in the expander, those tests are
  unchanged and still pass.
- **Not perfect:** at 1366 and 1100 px, a fight with two flags still has its Flags cell
  cut short ("little data, have m…"). The text is shown in full in "Flags in full" just
  below.

## Item 3: what to expect from this card (commit `4d43a9b`)

- **The sentence:** under the card table, and in the event report, for example "The model
  expects about 3.6 of the 5 picks to be right (80% range: 2 to 5)." A second sentence
  says it assumes the model's percentages are right and points to the walk-forward tier
  table. For an empty card, nothing is shown.
- **How it's worked out:** `src/card_outlook.py` computes the exact distribution of the
  number of correct picks, a Poisson-binomial over each favourite's own chance, by
  dynamic programming with no simulation.
  - X is the mean.
  - The range runs from the 10th to the 90th percentile, each defined as the smallest k
    with P(correct ≤ k) ≥ 0.10 (or 0.90).
- **Tests:**
  - matches brute-force enumeration of every outcome for 0 to 8 fights;
  - the probabilities sum to 1;
  - N = 1 and N = 0 behave (N = 0 shows nothing);
  - a 4-fight coin-flip card has mean 2, the 1-4-6-4-1 distribution and range 1 to 3;
  - the percentile definition, corner neutrality, and that the report and the app show
    it.

## Item 4: why the model picks who it picks (commit `d25dd00`)

- **The expander:** under the card table, one short paragraph per predicted fight, in
  card order. Each gives the three inputs that push most toward the pick and the one
  that pushes most against it, in plain words ("age: younger by 5.1 years", "rating: 85
  points higher", "reach: shorter by 1 in"). Fights with unresolved names never reach
  it.
- **Same numbers as the Predict tab:** `predict_fight` already runs `explain()`, the code
  behind the Predict tab's chart. It now also returns those contributions, turned to face
  fighter A. The model runs in sorted-id order, so the other order is an exact sign flip.
  The card table and CSV are unchanged.
- **Tests:**
  - the listed contributions plus the rest equal the log-odds exactly (the parts are
    checked against the full sum with `math.fsum`, and against the model's chance to
    1e-12);
  - swapping the fighters flips every sign exactly, in `explain` and in real card rows,
    and gives the same reasons;
  - plain labels;
  - the app shows one entry per fight and nothing while names are unresolved.

## Item 5: journal over time (commit `878cee8`)

- **The chart:** from 10 scored predictions, the Journal shows your cumulative accuracy
  after each fight date, with:
  - its 95% Wilson band;
  - the model's walk-forward accuracy (63.4%, dashed);
  - 50% (solid).

  Both reference lines are labelled in text. Below 10, there is a plain message
  instead.
- **Your hit rate by tier:** scored, right and hit rate for coin flip, lean and strong,
  with "too few to say" under 10 in a tier. The tier comes from the chance saved at the
  time. It replaces the journal's previous tier table, under the same heading. The
  model tab's tier table is unchanged.
- **The 30-prediction rule** for the verdict sentences is unchanged.
- **Tests:**
  - the cumulative numbers equal a direct calculation;
  - draws and pending rows are excluded;
  - tiers follow the saved favourite's chance, at the 55% and 65% edges;
  - "too few to say" works;
  - the app shows a message below 10 and the chart from 10, and keeps the 30 rule.
- **Chosen by me:**
  - **One point per fight date:** after all of that date's fights, so an event doesn't
    zig-zag.
  - **A 50% pick counts half right,** as the existing scorecard already does.

## Item 6: plain-English guide (commit `b1dd9d9`)

`docs/HOW_TO_USE.md` is one page with no jargon, linked from the top of the README. It
covers:
- what the app is and isn't;
- the launchers, including the test-journal one;
- predicting one fight;
- pasting and saving a card;
- recording results, with "Check for results" or by hand;
- coin flip, lean and strong, with their tested hit rates (about 54, 63 and 74 in 100);
- the "likely" range;
- the monthly refresh;
- what it can't know.

The only code block is the refresh command, written with `$HOME`, so it works from any
Windows account.

## Item 7: accessibility (commit `f070f55`)

**How I checked:**
- WCAG 2.1 contrast of every app colour against both theme backgrounds: 4.5:1 for small
  text, 3:1 for graphics.
- A colour-vision simulation (deuteranopia and protanopia) of the fighters' blue and
  orange.
- Every chart and coloured element, for meaning carried by colour alone.

**Real problem found and fixed:** small grey chart text was **3.59:1** on the light
background (4.5:1 needed). That covers the calibration charts' bin counts and the new
chart's reference labels.
- **Why not a theme-aware grey:** no single grey reaches 4.5:1 on both white and the
  dark background. I tried picking the grey from Streamlit's theme, but on the first run
  the theme is unknown, and in dark mode the labels came out dim.
- **Why not the default colour:** leaving the colour unset gives black text, which is
  invisible in dark mode.
- **The fix:** these labels are now dark text on a thin white outline (15.8:1), readable
  in both themes.

**Fine as it was:**
- lines, bars and reference lines (3.2–5.8:1);
- theme text, primary and link colours;
- blue and orange stay clearly different under both simulations;
- win, loss and draw markers already differ in shape;
- tiers, flags and badges are text;
- reference lines differ in dash and are labelled;
- the probability bar names both fighters with their percentages;
- the event report (6.5:1 and up).

**Left as it is:** the shaded uncertainty bands are faint in dark mode. Their values are
also in the tooltips and described in the captions.

**Tests:** `tests/test_accessibility.py` covers theme and chart contrast, that every chart
text goes through the outline, and that the shape, dash and label cues stay.

## Didn't fully work, or not done

- **Older layouts at 1100 px**, found in this round's screenshots but **not fixed**:
  - The Fighters tab cuts its big numbers ("Welter…", "Sout…", "15 A…").
  - The Predict tab's head-to-head tables scroll sideways.
  - The weights chart's axis title is cut when side by side.

  The Fighters numbers are `st.metric`s that an existing test checks by label. Fixing
  them properly means a layout change, so I left it for a separate decision.
- **First full-suite run: 1 failure, caused by me.** `test_replay_rebuilds_the_current_data_exactly`
  compares `README.md` byte for byte, and my scripted README edit had saved it with LF
  line endings instead of the CRLF of a normal Windows checkout. I restored CRLF. The
  file content was right; only the line endings differed. The suite was then run once
  more: see below.

## Rules 1 and 2: protected files and the journal

I hashed these with SHA-256 before starting and again at the end:
- `models/model.joblib`, `models/bootstrap_coefs.npz` and `models/metrics.json`;
- `reports/walk_forward.json` and the three `reports/preregistration_*.md`;
- the 7 files in `data/raw`.

**All 14 are unchanged**, and nothing was restored.

- **Your journal:** `data/predictions.csv` and `data/journal_backups` didn't exist before
  and don't exist now. Every test and screenshot used a temporary journal.
- **Documents folder:** no "UFC test journal" folder was created in your Documents.
- **Retest:** `src/retest_after_refresh.py` was not run, and the retest guard is
  untouched.

## Tests

- **Full local suite:** **395 passed**, 0 skipped. That is the earlier 346 plus the 49
  new (6 + 15 + 15 + 6 + 5, plus 2 new in `tests/test_event_mode.py`). That is the second
  full run, after the README line-ending fix above; the first was 394 passed, 1 failed.
- **Existing tests:** none was changed or weakened.
- **App checks:** the smoke tests ran after every app change.
- **Screenshots:** at 1600, 1366 and 1100 px (dark too where layout changed), in
  `<project folder>\..\ufc-app-screenshots\steps-round`.

## What I'd do next (ranked)

1. **Use the test launcher once, then the real one, on the next card:** paste, save, then
   use "Check for results" after the refresh, and watch the journal chart once you reach
   10 scored fights.
2. **Fix the remaining narrow-width spots:** the Fighters tab's numbers, the head-to-head
   tables, and the weights chart title side by side. This is look only, and needs one
   agreed change to the Fighters layout.
3. **Refresh when Greco publishes past 21 Nov 2026:** then run
   `python src\error_analysis.py` so every table includes the new fights.
