# UFC Fight Predictor

A machine-learning app that estimates each fighter's chance of winning a UFC fight,
using only what was known before the fight. It is a logistic regression on 14
pre-fight inputs (a Glicko rating, age, reach, striking and grappling rates and a few
others), trained on about 9,000 UFC fights from UFCStats and served through a
Streamlit app. Tested on 2,561 fights from 2022 to 2026 that it never trained on, its
favourite won 63% of the time. That is modestly better than simple rules, not a
betting edge. The project's main rule, enforced by tests, is that **a fight is only
ever predicted from information that was known before it happened.**

![Predict tab](screenshots/predict.png)

## What it does

- **Predict a fight:** pick two fighters and see each one's win chance with a likely
  range, the stats behind the pick, a side-by-side tale of the tape, how the fight might
  end (KO/TKO, submission or decision) and the two fighters' past meetings.
- **Fight card:** paste a whole event, one "A vs B" per line. Every fight is predicted
  in one table, with flags for thin data or long layoffs, a "what to expect" sentence
  and a printable one-page event report. Newcomers can get an information-only "Before
  the UFC" box (see [Pre-UFC records](#pre-ufc-records-for-newcomers)).
- **Fighters:** any fighter's record, rating, division rank, rating history and last
  five fights, plus division leaderboards.
- **Journal:** save predictions, record the results, and see how your picks score over
  time against the model's own track record.
- **How good is the model?:** the walk-forward results, a calibration chart and what
  the model has learned.

| Fight card | Fighters | How good is the model? |
|---|---|---|
| ![Fight card tab](screenshots/fight-card.png) | ![Fighters tab](screenshots/fighters.png) | ![How good is the model? tab](screenshots/model.png) |

*Screenshots use data up to 21 Nov 2026; the Fight card shows hypothetical matchups
between fighters who haven't met.*

## Headline numbers

Walk-forward test: each year from 2022 to 2026 is predicted by a model trained only on
earlier fights, and the five years are pooled (2,561 fights, Jan 2022 – Dec 2026).

| | Result | 95% interval |
|---|---|---|
| Accuracy (favourite won) | **63.4%** | 61.5% – 65.2% |
| Log loss (lower is better; coin flip 0.693) | **0.640** | 0.630 – 0.650 |
| Brier score (lower is better; coin flip 0.250) | **0.2245** | 0.220 – 0.229 |

The accuracy interval is a Wilson interval; the log-loss and Brier intervals come from
5,000 bootstrap resamples of the test fights. Simple rules on the most recent two years:
always pick the red corner 55.5%, pick the higher win rate 57.4%. These numbers aren't
compared with betting odds, which would be the real bar.

## What I learned

- **Leakage is the main danger.** It's easy to let a feature peek at the fight it is
  predicting, or at later fights. Every feature is rebuilt from scratch in the tests,
  fight by fight, and checked against the fast version; changing or deleting later
  fights must leave earlier inputs unchanged.
- **Two inputs carry most of the signal: age and the rating.** Removing age worsens log
  loss by 0.023 and removing the Glicko rating by 0.015. No single striking or grappling
  stat makes a clear difference on its own.
- **Replacing Elo with Glicko helped, a little:** 0.0061 lower log loss (95% interval
  0.0030 to 0.0090). That's somewhat optimistic, because the same test years were used to
  compare seven rating variants.
- **A strict promotion rule rejects most ideas.** A change is kept only if the whole 95%
  interval of its log-loss difference is below zero. Tested and **rejected**:
  - layoff length, an age curve, recent form, and all three together;
  - Elo with time decay, and Elo plus rating uncertainty;
  - damage absorbed, grappling style, and a striker-vs-grappler matchup term;
  - age effects by weight class and a calibration test (both pre-registered, both null);
  - temperature scaling and a Platt slope for calibration;
  - gradient boosting, which was no better than the logistic regression (slightly worse on
    average);
  - hand-collected pre-UFC records for one division, which didn't improve the model.
- **One test window can mislead.** A single two-year window once gave 66.1%; pooled
  walk-forward years give the steadier 63.4%. Results are reported with intervals for
  that reason.
- **Probabilities matter more than picks.** The model is judged mainly on log loss and
  calibration: when it says 70%, that fighter should win about 70% of the time, and it
  does to within about 4 points in every 10-point band.

## How it was built

- **Stack:** Python 3.15, pandas, scikit-learn (logistic regression), Streamlit and
  Altair for the app, pytest for about 450 tests (leakage checks, the app itself, the
  data refresh), and GitHub Actions for CI.
- **Process:** every candidate change goes through the same walk-forward comparison and
  is logged in `reports/experiments.csv`, with a write-up in `reports/`. Some tests were
  pre-registered before they were run (`reports/preregistration_*.md`).
- **Built with Claude Code.** I built this project with Claude Code, Anthropic's AI
  coding assistant: I set the goals and the rules (no leakage, pre-registration, the
  promotion rule) and decided what to keep, and Claude Code wrote and tested most of the
  code and drafted the reports. The app itself is a machine-learning model: logistic
  regression on a Glicko rating system, evaluated walk-forward.

## How to run it

1. **Set up Python** (see [Setup](#setup-windows-11-powershell)).
2. **Get the data once** (see [Data](#data)): it isn't included in this repository.
3. **Build the files and start the app:**

   ```powershell
   python src\clean.py; python src\features.py; python src\train.py
   python src\uncertainty.py; python src\evaluate.py
   streamlit run app.py
   ```

   The trained model and headline numbers are committed, so after building the data
   files you can also skip straight to `streamlit run app.py`.

**Just want to use the app?** See the plain-English guide,
[docs/HOW_TO_USE.md](docs/HOW_TO_USE.md). It doesn't assume any coding.

## Data

**The fight data is not included in this repository.** It comes from
[UFCStats](http://ufcstats.com) via the free dataset at
[github.com/Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats),
which is licensed **GPL-3.0**. Nothing from it is committed here: `data/` is
git-ignored.

To build the data from scratch (PowerShell, from the project folder):

```powershell
git clone --depth 1 https://github.com/Greco1899/scrape_ufc_stats ..\greco-data
python src\adapt_greco.py --greco ..\greco-data --out ..\ufc-raw
mkdir data\raw
copy ..\ufc-raw\*.csv data\raw
python src\clean.py; python src\features.py; python src\train.py
```

`adapt_greco.py` converts Greco's CSVs into this project's raw format. It never writes
into `data\raw` itself, so it converts into a folder beside the project and you copy the
files in.

After that, keep the data up to date with the existing refresh script, which pulls the
latest Greco CSVs and refreshes your data safely (dry run first; it changes nothing
until you type YES):

```powershell
python src\refresh_greco.py --greco ..\greco-data --dry-run
python src\refresh_greco.py --greco ..\greco-data
```

**How close a fresh build gets:** the committed model and numbers were built from the
author's copy, which started from a Kaggle copy of the same UFCStats data and was then
refreshed from Greco. Building from Greco alone (checked on 3 Dec 2026) gives 8,907
fights instead of 9,002. The difference is UFC 2 and a few early bouts whose fighters
Greco's data can't identify on its own. The single-window test result was the same:
64.65% vs 64.64% accuracy, log loss 0.635 vs 0.637.

The test suite's `needs_data` tests use this data. CI on GitHub skips them; run the full
suite locally after building the data.

## Results

**63.37% accuracy and a log loss of 0.6398 on 2,561 fights (Jan 2022 – Dec 2026).**

These come from walk-forward testing (`src/evaluate.py`): each year is
predicted by a model trained only on fights before 1 January of that year,
and the five test years are pooled.

| Test year | Fights | Accuracy | Log loss (lower is better) |
|---|---|---|---|
| 2022 | 506 | 64.0% | 0.640 |
| 2023 | 504 | 59.3% | 0.649 |
| 2024 | 513 | 63.9% | 0.639 |
| 2025 | 513 | 66.1% | 0.631 |
| 2026 (to 12 Dec) | 525 | 63.4% | 0.641 |
| **Pooled** | **2,561** | **63.37%** | **0.6398** |

A coin flip scores 50% and 0.693.

Re-scored on 21 Dec 2026 after the data refresh, which added the fights from
5 to 12 Dec 2026. Before it, the same test gave 63.44% / 0.6398 on 2,538 fights
(Jan 2022 – Nov 2026). The 29 Nov 2026 refresh before that added 15 Aug to
21 Nov 2026; before it, the test gave 63.68% / 0.6373 on 2,357 fights (Jan 2022 –
Aug 2026). Both drops come from the new 2026 fights, on which the model did worse
than its average.

**The model changed in Nov 2026.** Its rating input is now a Glicko rating
instead of an Elo rating. On the 2,357 fights before the refresh, the old Elo
model scored **62.45% / 0.6434** and the Glicko model 63.68% / 0.6373, so the
Glicko model was 1.2 points more accurate with 0.0061 lower log loss. That gain was measured on test years that had already
been used to compare seven rating candidates, so treat it as somewhat
optimistic. The old model is tagged `model-elo-v1` in git and can still be
rerun with `python src\evaluate.py compare elo_k64`.

**Single-window result.** `src/train.py` also tests on one window, the last two
years (1,051 fights, Dec 2024 – Dec 2026), trained on fights before it. That
window gives 64.8% accuracy and 0.637 log loss. (Before the 29 Nov 2026
refresh, the window Aug 2024 – Aug 2026 gave 66.1% and 0.628, and the old Elo
model 64.8% and 0.632 there.) One window can be lucky or unlucky, so use the
pooled numbers above as the headline. Baselines on that same window:

| Method (single window) | Accuracy | Log loss |
|---|---|---|
| This model | 64.8% | 0.637 |
| Same model without the Glicko rating | 63.2% | 0.648 |
| Pick the higher win rate | 57.4% | – |
| Always pick the red corner | 55.5% | 0.701 |
| Coin flip | 50.0% | 0.693 |

"Without the Glicko rating" uses the same inputs minus the rating. (The old
README's 63.0% / 0.645 row was the earlier model before any rating, which also
used win rate, streak and fight count.)

On that window the predicted percentages are well calibrated: in every
10-point band, the fighter's real win rate is within about 5 points of the
predicted one.

## Model card

- **What it predicts:** each fighter's chance of winning a UFC fight, from stats
  known before the fight (logistic regression with a Glicko rating; corners ignored).
- **Data:** UFCStats, UFC events only, through **12 Dec 2026**: the Kaggle
  dataset "UFC DATASETS 1994-2026" (CC0) up to 8 Aug 2026, then 15 Aug – 12 Dec
  2026 from the Greco1899/scrape_ufc_stats data on GitHub (the same UFCStats
  pages; `reports/data_source_greco.md`).
- **Headline results** (walk-forward: each year 2022–2026 predicted by a model
  trained only on earlier fights; 2,561 fights pooled):

  | Model | Accuracy | Log loss | Brier |
  |---|---|---|---|
  | Glicko model (current) | 63.37% | 0.6398 | 0.2245 |

  Lower log loss and Brier are better; a coin flip scores 50%, 0.693 and 0.250.
  On the 2,357 fights before the Nov 2026 refresh, the Glicko model scored
  63.68% / 0.6373 / 0.2235 and the original Elo model (tag `model-elo-v1`)
  62.45% / 0.6434 / 0.2263.
- **Limitations:**
  - The same five test years were used to compare many candidates, so the
    Glicko model's margin over Elo is somewhat optimistic.
  - The gains are small: 0.0061 log loss over Elo (95% interval 0.0030 to 0.0090).
  - The data stops on 12 Dec 2026 and stays stale until the next update
    (see "Refreshing the data"). 10 fights from Aug–Nov 2026 are missing
    because a fighter couldn't be identified (`reports/missing_fights_after_refresh.md`).
  - It has not been compared with betting odds. It is not betting advice.
- **Run it:**

  ```powershell
  python src\evaluate.py   # walk-forward results
  streamlit run app.py     # the app
  ```

## Setup (Windows 11, PowerShell)

Tested with Python 3.15.2 only; other Python versions are untested.

A fresh clone has the code, the trained model and the headline numbers, but not the
fight data: build it first (see [Data](#data)).

```powershell
git clone https://github.com/curtis971/ufc-fight-predictor.git
cd ufc-fight-predictor
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell says "running scripts is disabled", run this once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## Run the app

The trained model is included in the repository; the fight data isn't, so build it
once first (see [Data](#data)). Then:

```powershell
streamlit run app.py
```

**One-click launchers (Windows):** double-click a launcher in the project folder.

- **`start_app.bat`:** starts the app with your real journal.
- **`start_app_test_journal.bat`:** starts it in TEST MODE. Predictions go to a
  throwaway `Documents\UFC test journal\test-journal.csv`, never your real
  `data\predictions.csv`, and the app shows an amber "Test journal in use" banner at
  the top.

If `.venv` is missing, a launcher says how to create it and waits.

To put a launcher on the desktop:
1. Right-click the `.bat` file. On Windows 11, choose **Show more options** first.
2. Choose **Send to**, then **Desktop (create shortcut)**.

The shortcut still runs the file from the project folder, so leave the file there.
Close the black window (or press Ctrl+C in it) to stop the app.

- **Predict a fight:** pick two fighters and see each one's win chance, a
  side-by-side stat comparison, and a chart of which stats pushed the prediction.
- **How good is the model?:** test results against baselines, a calibration
  chart, and the model's weights.

### App features

- **Why panel:** a bar chart of each stat's contribution to the prediction
  (the model's weight × the standardized A-minus-B difference), pushing toward
  one fighter or the other, plus a sentence naming the top two factors. The
  bars plus the intercept (zero, since the model ignores corners) add up exactly
  to the model's log-odds.
- **Low-data warning:** a note that the prediction is less reliable when either
  fighter has fewer than 3 UFC fights or more than 365 days since their last one.
- **Data freshness:** the Predict tab and every tab's footer say "Data up to <date>
  (<n> days ago)"; after 21 days a quiet amber note says newer fights are not in the
  ratings. Each fighter on the Predict card shows when they last fought, flagged
  "long layoff: rating less certain" after 18 months.
- **Uncertainty ranges:** "likely x%–y%" under each win chance (and a Range column in
  the Fight card): how much the estimate would move if the model had been trained on
  different past fights (`python src\uncertainty.py`, 200 bootstrap refits). It does
  not include injuries, camp changes or luck.
- **"Did you mean?":** on the Predict tab, "Can't find a fighter?" searches with typos,
  missing accents or swapped first/last names allowed and offers up to 3 names; nothing
  is picked until you click one.
- **Prediction journal:** "Save this prediction" stores the time, both fighters,
  the fight date you enter, each fighter's win chance and the model version
  (git commit) in `data/predictions.csv`. That file is git-ignored, so it stays
  private. The **Journal** tab lists your saved predictions, lets you record the
  winner after the fight, and shows the running accuracy and log loss on finished
  fights (draws and no contests aren't scored), with a scorecard (accuracy interval,
  confidence tiers, a calibration chart from 30 scored predictions).
  - **Backups:** before every change the previous version is copied to
    `data\journal_backups\predictions_<timestamp>.csv` (git-ignored; the newest 30 are
    kept). "Download journal as CSV" saves a copy to your computer (nothing is sent
    anywhere). To restore, copy a backup over `data\predictions.csv`.
  - **Integrity check:** on load, duplicate predictions, win chances outside 0–1 and
    winners who are neither fighter are listed in a warning. Nothing is fixed or
    deleted automatically.
  - **Waiting for a result:** the top of the tab counts predictions with no winner
    yet and groups them by event date. The table hides the save time and model
    version unless you switch on **Show all columns**.
  - **Over time:** from 10 scored predictions, a chart of your cumulative accuracy
    with its 95% Wilson band, the model's walk-forward accuracy (dashed) and 50%.
    Next to it is your hit rate per tier ("too few to say" under 10 in a tier). The
    verdict sentences still wait for 30 scored predictions.
  - **Check for results (results helper):** after a data refresh, this looks up each
    waiting prediction in the current data (the same two fighters, exact names,
    within 3 days of the saved fight date) and proposes the winner, or "draw / no
    contest". Every proposal has its own checkbox, all unticked. Only the rows you
    tick are written, when you press **Write ticked results** (after the usual
    backup). Fights not found, or ambiguous, stay waiting with the reason shown.
    Nothing is ever written automatically.
- **Fight card (event mode):** the workflow for the next card.
  1. Paste the event, one "Fighter A vs Fighter B" per line, and set the fight date
     (and, optionally, the event name).
  2. One table shows the whole card in the order you pasted it (toggle for strongest
     first). It is narrow enough to fit a small window without scrolling sideways:
     the fight, both win chances in one "A / B" column, the likely range, the tier
     (coin flip / lean / strong) and flags (little data or a layoff over a year;
     different divisions; have met before). **Show all columns** opens the full table,
     with the pick and "goes the distance"; the CSV always has every column.
     - **What to expect:** a sentence under the table, such as "The model expects about
       3.6 of the 5 picks to be right (80% range: 2 to 5)". It comes from the exact
       distribution of the number of correct picks (a Poisson-binomial over the
       favourites' own chances, computed exactly with no simulation;
       `src/card_outlook.py`). It assumes the model's percentages are right.
     - **Why the model picks who it picks:** for each fight, the three inputs that push
       most toward the pick and the one that pushes most against it, in plain words
       ("age: younger by 4 years"). It uses the same breakdown as the Predict tab's chart.
  3. Names that are ambiguous or not found are never guessed: each gets "Did you mean:
     ...?" (up to 3 names) and a dropdown to pick the right fighter. The fight stays
     listed as "needs attention", and nothing is predicted or saved, until every name
     is settled.
  4. **Save all to journal** saves every fight in the table with the fight date,
     skips fights already saved (same two fighters, fight date and model version),
     says how many were skipped and lists exactly what was saved.
  5. **Download event report** gives one self-contained HTML page (no internet needed,
     prints on A4): the card, the data's date, what the tiers mean with the model's
     walk-forward accuracy per tier (from `reports/walk_forward.json` and
     `reports/walk_forward_predictions.csv`), and an honest note.

  An **Example** card from the latest event is included.
  6. **Before the UFC** (newcomers only): for each fighter with 2 or fewer UFC fights
     before the "Stats as of" date, or not in our data at all, a small box shows:
     - their pro record before the UFC;
     - their finish rate (KO, TKO or submission wins as a share of wins);
     - whether they fought on the Contender Series;
     - their last pre-UFC fight date and last five bouts.

     It is labelled "Shown for information. Not used in the prediction." The model never
     sees it: a test checks the card's predictions are identical with and without it.

     A fighter with no UFC fight yet isn't in `data/processed/fighters.csv`, which holds
     only fighters who appear in a UFC fight. So they show as "not in our data" and get
     no prediction, as before, but their box still appears.

     The boxes read a local cache only; the app never calls the API (see
     [Pre-UFC records](#pre-ufc-records-for-newcomers)).
- **Fighters:** pick any fighter to see their division, age, height, reach, stance,
  UFC record (no contests listed separately), Glicko rating and rank among active
  fighters in their division, a chart of their rating after each fight (shaded band =
  rating ± 1.96 × RD, Glicko's uncertainty; markers for wins and losses; shown from 3
  UFC fights) and their last 5 fights. Below it, a leaderboard of the top 15 active fighters (last UFC fight
  within 540 days) in any division. Everything uses only fights before the
  "Stats as of" date.
- **How it might end:** on the predict tab, the chances of KO/TKO, submission and
  decision, with "goes the distance" as the headline (pick 3 or 5 rounds and title
  fight). It uses both fighters' finishing and defensive tendencies, not who wins,
  so swapping the fighters gives the same numbers. The Fight card table and CSV get a
  "Goes the distance" column (assuming 3 rounds, non-title). Walk-forward log loss
  0.988 vs 1.012 for base rates by weight class and rounds (`reports/method_model.md`).
- **Head to head:** on the predict tab, the two fighters' past meetings and their
  results against common opponents, using only fights before the "Stats as of"
  date. It's context only: the model doesn't use it.
- **Where it is weaker (descriptive only):** on "How good is the model?", accuracy and
  log loss with 95% bootstrap intervals for the walk-forward test fights, sliced by
  weight class group, experience, layoff, title fights, finish vs decision and year
  (`python src\error_analysis.py`, full write-up in `reports/error_analysis.md`).
  Groups under 100 fights say "too few to say". Slicing many ways produces some
  striking numbers by chance, so nothing there is a finding until it is
  pre-registered and retested on new fights. So far no slice's log loss interval
  separates from another's.
- **Start-up checks:** if a file the app needs is missing or can't be read
  (`data/processed`, `models/model.joblib`, `models/metrics.json`,
  `reports/walk_forward.json`), the app shows a plain message with the `git checkout`
  that restores it and the exact commands that rebuild it, instead of a Python error.
  If the model or the headline numbers are older than the data, a warning says which
  command updates them.

## Rebuilding from the raw data

1. **Get the raw data** into `data\raw\` (see [Data](#data); not committed). The
   original Kaggle dataset, "UFC DATASETS 1994-2026" by neelagiriaditya, has the same
   7-file layout if you prefer it.
2. **Run the pipeline:**

```powershell
python src\clean.py      # -> data\processed\fights.csv, fighters.csv
python src\features.py   # -> data\processed\features.csv
python src\train.py      # -> models\model.joblib, metrics.json, charts
python -m pytest         # leakage and app tests
python src\evaluate.py   # walk-forward results (headline numbers)
```

## Refreshing the data

Download a newer copy of the Kaggle dataset and extract it to its own folder,
**not** `data\raw\`. Then run:

```powershell
python src\refresh_data.py --from C:\path\to\new-download --dry-run   # report only, changes nothing
python src\refresh_data.py --from C:\path\to\new-download             # apply it
```

It works offline and stops, changing nothing, at the first problem:

1. The new files must have the same columns as `data\raw\`.
2. Every fight already known must be unchanged in the new download: events,
   results, round stats, bonuses, and fighters' height, reach, stance and date
   of birth. Changes that are only whitespace or number formatting are allowed.
   A blank fighter detail being filled in is listed but allowed. Fighters'
   career averages are a snapshot of the scrape date, so they are expected to
   change and aren't compared.
3. It reports the new events, fights and fighters (events after the current
   last date), and runs data checks: no duplicate ids, every fight has two known
   fighters, valid results, no future dates, and nobody in two fights on one
   night (only the early tournament nights already in the data are allowed). It
   also lists fighters who share a name.
4. **Out-of-sample check:** the current model, trained only on fights up to the
   old last date, predicts the new fights. Its accuracy, log loss and Brier
   score are shown next to the old Elo model's and "pick the higher Glicko
   rating". The new fights are a small sample, so treat this as a rough check.

Without `--dry-run` it then backs up `data\raw\` and `data\processed\` to
`data\backup_<date>\` (not committed), copies the new raw files in, rebuilds the
processed data and features, and retrains. It also updates this README's "data
through" lines and writes `reports\refresh_<date>.md`. The app's "Fight data
through" banner reads the date from the data, so it updates by itself. The
walk-forward headline numbers are **not** re-run: run `python src\evaluate.py`
and update them by hand.

**From the Greco data in one command:** `python src\refresh_greco.py --greco C:\path\to\greco-data --dry-run` clones (or updates) Greco1899/scrape_ufc_stats into that folder, converts it with `src\adapt_greco.py --base data\raw` into a new dated folder beside it, and shows the refresh dry-run report; it changes nothing.
Without `--dry-run` it then asks you to type YES (or pass `--yes`), runs the real refresh, `python src\evaluate.py` and the retest dry run, and stops at the first step that fails.
It ends by listing the README lines whose numbers changed, old and new side by side, to update by hand; it never scrapes ufcstats.com or runs code from the Greco repo.

After each refresh, run `python src\retest_after_refresh.py --dry-run`. Once it reports at least 300 decided fights after 21 Nov 2026, run it once without `--dry-run` (rules: `reports/preregistration_after_refresh.md`).

## Pre-UFC records for newcomers

Before a card, fetch the newcomers' pre-UFC records for the Fight card tab's **Before
the UFC** boxes:

```powershell
python src\fetch_card_records.py "Name 1" "Name 2"
```

- **Who is fetched:** list the whole card if you like. It fetches only fighters with 2
  or fewer UFC fights in our data, or not in it at all, who aren't cached yet. It prints
  what it skipped, how many requests it used and how many are left. Add
  `--usage-at-end` to confirm the remaining allowance with one more request.
- **Source and key:** the MMA Calendar Fight Data API (`api.ufcalendar.com`). The key
  is read from the `UFCAL_API_KEY` environment variable and is never printed or saved.
- **Free plan:** about 100 requests a month and 10 a minute. The command:
  - checks `/v1/usage` first and won't fetch if fewer than 50 are left, keeping a
    buffer;
  - spaces requests at least 7.5 seconds apart;
  - makes at most 40 per run;
  - stops at once, with no retry, on 401, 403, 429 or a 5xx.
- **One request per fighter**, plus at most one name search if the guessed name misses.
- **Log:** every request goes to `reports/pro_records_fetch_log.csv`.
- **The cache stays on this machine:** raw responses are saved in
  `data/pro_history_raw/`, which is git-ignored, because the provider's terms forbid
  redistributing the raw data. Don't commit or share that folder.
- **Cleaning rules:** see `reports/api_coverage_test_2026-12-01.md` and
  `reports/pro_records_panel_2026-12-01.md`.

## Card pipeline

One command from a pasted card to a finished report, with the app's own code:

```powershell
python src\run_card.py --card card.txt --event "UFC 330" --fight-date 2026-12-20 `
    [--as-of 2026-12-19] [--fetch-records] [--save-to-journal] [--out reports\card_runs\]
```

It automates the Fight card tab's steps: parse the card (`--card -` reads stdin),
check the names, predict, and write the reports. It makes no judgement calls of its own.

- **Names:** matched exactly (case and accents ignored) or not at all. Ambiguous or
  unknown names are never guessed: the fight is skipped and listed under "Needs a human"
  with the app's did-you-mean suggestions. UFC debuts, and fighters with no UFC fight
  before "Stats as of", get "no prediction".
- **Predictions:** the same model and code path as the app (`fight_card.roster` and
  `predict_fight`, with the likely range, tier and flags). A needs-data test checks that
  the table is identical to the app's for the same card and date. The Markdown report
  adds notes for unknown height or reach and long layoffs, the expected number of correct
  picks (from the model's chances, as in the app, and from the walk-forward tiers) and
  the least certain fights.
- **Output** (in `--out`, git-ignored): `<event>_<date>.md`, the app's HTML event report
  `<event>_<date>.html`, and `<event>_<date>_log.json` (arguments, dates, counts, skipped
  lines and why, requests made; never the API key).
- **Defaults are safe:** "Stats as of" is the day before the fight date; no network
  access unless `--fetch-records`, which runs `src/fetch_card_records.py` with all its
  limits; nothing is saved to the journal unless `--save-to-journal`, an interactive
  terminal and a typed YES after the full list (duplicates are skipped).

**Shared names.** When two fighters share a name, a card line can say which one it means
with a bracket after the name: the weight class of their latest UFC fight
(`Bruno Silva [Flyweight] vs Jafel Filho`; case and accents ignored, `[Women's
Strawweight]` in full), or `[id:<first 8 characters of the fighter id>]` when the class
doesn't tell them apart. It is parsed once, in `src/fight_card.py`, so the app's Fight
card tab and `src/run_card.py` read it the same way. A bracket that matches no one, still
matches two, or contradicts the only fighter of that name is never guessed around: the
line stays under "Needs a human" (or "Needs attention" in the app) with the reason, and
both list the exact text to type for each fighter, e.g. `Bruno Silva [Flyweight]` (5-6,
1 D/NC, last fought 2026). A name only one fighter has works as before, and the journal
saves plain names.

## Tests

- **Locally:** `python -m pytest` runs every test (about 3 minutes here; much longer if the PC is busy,
  e.g. just after a restart).
- **Quick check:** `python -m pytest -m "not slow"` skips the 12 slowest tests (marked `slow`: the
  brute-force leakage checks, the data-refresh replays and two full app runs) and takes about half the
  time. Run the full suite before committing; CI always runs every test it can (see below).
- **On GitHub (CI):** `.github/workflows/tests.yml` runs on every push and pull request with
  `CI=true`, read-only permissions and no secrets. It runs everything that works from a fresh
  checkout, which has the code and the saved models but no fight data: about 330 tests.
- **Only locally:** tests marked `needs_data` (about 120: the leakage checks on real fights, the
  app tests, the data-refresh replays) need the fight data in `data/processed` and `data/raw`,
  which isn't in the repository, so CI skips them. Build the data (see [Data](#data)) and run
  the full suite locally before committing.

## How it works

### Data (`src/clean.py`)

- Keeps **UFC events only**: 9,026 fights from 1993 to Dec 2026. It drops other
  promotions that UFCStats also hosts (PRIDE, Strikeforce, …) and UFC-run shows
  that don't count on a fighter's UFC record (Dana White's Contender Series,
  Road to UFC).
- Adds up the round-by-round stats into per-fight totals and works out how many
  seconds each fight lasted.
- **Doesn't use `master.csv` or the career stats in `fighter.csv`.** They were
  copied from each fighter's profile on the scrape date, so they include fights
  that hadn't happened yet. For example, Alistair Overeem shows the same
  strikes-per-minute in 2002 as in 2021.

### Features without leakage (`src/features.py`)

- For each fighter, it keeps running totals of their record and stats, then
  **shifts them down by one fight date**. Each fight therefore only sees fights
  from earlier dates. Shifting by date rather than by fight means early UFC
  tournament bouts on the same night can't see each other.
- Age is calculated on the fight date from date of birth.
- **Glicko rating** (Glicko-1, Glickman 1999): like Elo, everyone starts at
  1500 and points move from loser to winner, with upsets moving more. Glicko
  also tracks how *sure* it is of each rating (the rating deviation, RD: 350 at
  debut, shrinking with each fight and growing again with time out, back to 350
  after about 5 years away). An uncertain rating moves more, and beating an
  opponent whose rating is uncertain counts for less. Draws pull the two
  ratings slightly together, and no contests change nothing. Each fight night
  is one rating period: a fight uses ratings from before its date, and all of
  that night's results are applied afterwards. Only the rating goes into the
  model, not the RD. All constants were fixed in advance (`src/features.py`),
  nothing tuned.
- Each feature is a **difference, Fighter A minus Fighter B**: Glicko rating,
  experience, win rate, streak, layoff, finish rate, age, height, reach, strikes
  landed and absorbed per minute, striking accuracy and defense, takedowns per
  15 minutes, takedown accuracy and defense, and stance (southpaw vs orthodox).

`tests/test_leakage.py` checks this by:

- recalculating sampled fights the slow, obvious way and comparing;
- replaying the full Glicko history night by night for sampled fights,
  including same-night tournament bouts, and checking the ratings match;
- **scrambling every result after a cutoff date** and confirming that no
  feature on or before that date changes, and that flipping one night's
  results doesn't change that night's ratings;
- checking that swapping every fight's corners negates the rating difference;
- checking that debut fighters have no history and start at a rating of 1500.

These tests fail if the shift is removed, or if ratings are taken from after a
fight instead of before it. `tests/test_predict.py` also checks that the app's
**Stats as of** date gives exactly the batch pipeline's prediction for past
fights (ratings built only from fights before that date).

### Model (`src/train.py`)

- **Logistic regression:** one weight per stat, so every prediction can be
  explained exactly.
- **Time-based split:** trains on fights from 23 Feb 2001 to 7 Dec 2024, and
  tests on fights from 14 Dec 2024 to 12 Dec 2026.
- **Corner-neutral:** each training fight is also used with the fighters
  swapped, and the model has no "red corner bonus" term. Swapping two fighters
  in the app therefore swaps their percentages exactly.
- Unknown stats count as "no difference". Scaling is learned from training data
  only.
- **A rating** was first added as Elo (K = 64), because it clearly improved the
  single-window test results (log loss 0.645 to 0.632). In Nov 2026 the
  **Glicko rating** replaced it: in walk-forward testing it beat the Elo model
  by 0.0061 log loss (95% interval of the paired bootstrap 0.0030 to 0.0090)
  and was better in all 5 test years. On the single window, the model with the
  Glicko rating beats the same model without it by 0.014 log loss (95% range
  +0.004 to +0.024 on 2,000 bootstrap resamples).
- Some stats are shown in the app but **not used by the model**:
  - **Knockdowns and submission attempts:** on their own they had almost no
    link to winning in the training data, and their overlap with strikes
    landed gave them misleading negative weights.
  - **Win rate, streak and prior UFC fights:** the rating already sums up a fighter's
    record and their opponents' strength. With a rating in, these got misleading
    negative weights ("a better win rate hurts you"). Dropping them was
    slightly better on a validation split inside the training period.
- The app's model is retrained on all fights with the same recipe. The results
  above come from versions that never saw the fights they were tested on.

### Evaluation and experiments (`src/evaluate.py`)

- **Walk-forward:** the last 5 years with at least 200 fights (2022–2026), each
  predicted by a model refit on everything before 1 January of that year.
- **Baseline:** the current model (Glicko rating since Nov 2026). The old Elo
  model is the candidate `elo_k64`.
- **Sanity check:** every run first reproduces the current model's
  single-window result from `models/metrics.json` (now 64.80% / 0.6367 /
  Brier 0.2227) and stops if it doesn't match.
- **Comparing a candidate:** `python src\evaluate.py compare <candidate>`. It
  scores the candidate and the current model on the same fights (2,357 before
  the Nov 2026 refresh, 2,561 now) and takes
  2,000 paired bootstrap resamples of the per-fight log loss difference. A
  candidate is promoted only if the whole 95% interval is below zero. Results
  go to `reports/`, with one row per candidate in `reports/experiments.csv`.
- **Promoted:** the Glicko rating (`elo_glicko_only`, see
  `reports/elo_variants.md`), which became the baseline on 26 Nov 2026 (noted
  in `reports/experiments.csv`). The rows before that note were scored against
  the old Elo baseline (pooled log loss 0.6434).
- **Tried before that, not promoted** (against the old Elo baseline, see
  `reports/feature_groups.md`):

  | Candidate | Pooled log loss | Difference (95% interval) |
  |---|---|---|
  | Temperature scaling | 0.6427 | −0.0007 (−0.0027 to +0.0013) |
  | A. Layoff (log days, over a year, debut flag) | 0.6439 | +0.0005 (−0.0031 to +0.0042) |
  | B. Age curve ((age − 30)², age-unknown flag) | 0.6423 | −0.0011 (−0.0023 to +0.0002) |
  | C. Recent form (last 3, smoothed) | 0.6441 | +0.0007 (−0.0010 to +0.0024) |
  | A + B + C | 0.6434 | −0.0000 (−0.0040 to +0.0042) |

  The candidate feature groups are opt-in in `src/features.py`
  (`build_features(..., groups=[...])`). They follow the same pre-fight rule
  and are checked by `tests/test_feature_groups.py`. `features.csv` and the
  saved model don't include them.
- **Pre-registered since the Glicko model** (each written down and committed before it
  was run, run once, strict rule; all DON'T PROMOTE, all null results):
  - Gradient boosting, damage, grappling style, matchup (`reports/gradient_boosting.md`,
    `reports/feature_round_2.md`): to be retested on fights after 21 Nov 2026
    (`reports/preregistration_after_refresh.md`).
  - Age x weight class (`reports/age_by_weight_class.md`): −0.00013 (−0.00073 to
    +0.00050), better in 3 of 5 years.
  - Calibration, slope-only Platt scaling (`reports/calibration_test.md`): +0.00043
    (−0.00049 to +0.00147), better in 2 of 5 years. The model's percentages are already
    about as well calibrated as a one-number correction can make them.

## Limitations

- The data ends on 12 Dec 2026. To update it, see "Refreshing the data".
- Height and reach come from current fighter profiles, not the values at fight
  time. They rarely change, but this is a small compromise.
- Fighters with only one or two UFC fights have unreliable averages. The app
  warns when this applies.
- The model ignores injuries, short-notice fights, weight cuts, and fights
  outside the UFC.
- This is a learning project, not betting advice.

## Project layout

```
app.py                  Streamlit app
src/clean.py            raw CSVs -> tidy fights / fighters tables
src/features.py         leakage-safe pre-fight features
src/train.py            training, single-window evaluation, charts
src/evaluate.py         walk-forward evaluation and candidate comparison
src/refresh_data.py     offline data refresh from a newer Kaggle download
reports/                experiment results (comparisons, calibration, experiments.csv),
                        pre-registrations (preregistration_*.md), methods_note.md,
                        data_checks.md, age_by_weight_class.md, calibration_test.md
src/predict.py          one matchup -> probability + per-stat explanation
src/journal.py          the app's prediction journal (save, record results, score)
src/fight_card.py       the app's Fight card tab (parse a card, match names, flags, compact view)
src/run_card.py         card pipeline: a pasted card to a report in one command
src/card_outlook.py     "what to expect": exact distribution of the number of correct picks
src/card_why.py         "why the model picks who it picks" for each fight on a card
src/event_report.py     the Fight card's self-contained HTML event report
src/results_helper.py   the Journal's "Check for results" (propose, write only what you tick)
src/error_analysis.py   descriptive slices of the walk-forward results (reports/error_analysis.md)
src/app_checks.py       the app's start-up checks (missing or out-of-date files)
src/method.py           how the fight ends (KO/TKO, submission, decision) and its walk-forward test
src/profiles.py         the Fighters tab (records, ranks, rating history with the RD band)
src/freshness.py        "Data up to ..." and layoff flags
src/uncertainty.py      bootstrap refits for the uncertainty ranges
src/scorecard.py        confidence tiers, calibration bins, Wilson intervals, journal over time
docs/HOW_TO_USE.md      plain-English guide for using the app
start_app.bat           one-click launcher (start_app_test_journal.bat: with a test journal)
src/data_checks.py      read-only data sanity report (reports/data_checks.md)
src/age_by_class.py     pre-registered age x weight-class test (null result)
src/calibration_test.py pre-registered calibration test (null result)
tests/                  leakage, prediction, journal and harness tests, app smoke test
data/processed/         cleaned data (built locally, not committed)
data/raw/               raw UFCStats data (built locally, not committed)
models/                 trained model, metrics, charts (committed)
```

## Data source and licence

- **Code:** this repository's own code is released under the MIT licence (see
  `LICENSE`).
- **Fight data (not included):** the statistics come from
  [ufcstats.com](http://ufcstats.com), via
  [Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats)
  (GPL-3.0). The author's copy started from the Kaggle dataset "UFC DATASETS
  1994-2026" by neelagiriaditya (CC0). This project has not reviewed ufcstats.com's
  terms of use, so check them before any commercial use.
- **Pre-UFC records (optional, not included):** from the MMA Calendar Fight Data API,
  fetched with your own key. Its terms forbid redistributing the raw data, so the cache
  stays in the git-ignored `data/pro_history_raw/`.
