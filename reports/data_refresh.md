# Data refresh – 26 Nov 2026: stopped, source blocked

## Update: the Kaggle route replaces scraping

ufcstats.com blocks automated requests, so scraping is dropped and
`src/ufcstats.py` has been removed. New data will come from a newer Kaggle
download of "UFC DATASETS 1994-2026", which has the same 7 files and the same
ufcstats IDs. Apply it offline with:

```
python src/refresh_data.py --from <folder with the new CSVs> --dry-run   # report only
python src/refresh_data.py --from <folder with the new CSVs>             # apply
```

The tool compares every known fight with the new download, lists what's new,
runs the data checks, and scores the new fights out of sample. It stops and
changes nothing if anything is wrong. Otherwise it backs up the data, replaces
the raw files, rebuilds, retrains, and updates the README's "data through" lines.
How it's tested, and the judgment calls, are in
"Offline refresh tool: notes" at the end of this file.

**Result: nothing was added.** The fight data still ends on **8 Aug 2026**.
ufcstats.com answered with an anti-bot challenge page instead of content. The
safety rules say to stop on a block, not work around it, so collection stopped
after the first content request. No raw, processed, model or report data was
changed.

## What was done

| Step | Status |
|---|---|
| Branch `data-refresh` created from `main` (1793ee5) | done. `main` was not touched. |
| Backup of `data/raw` and `data/processed` to `data/backup_2026-11-26/` | done (23 MB). Verified identical to the originals with `diff -r`. |
| `data/backup_2026-11-26/` added to `.gitignore` | done |
| 1a. Newer Kaggle version | **skipped:** no Kaggle CLI is installed and there are no credentials (`~/.kaggle/kaggle.json` and `KAGGLE_USERNAME` are both absent). |
| 1b. ufcstats.com robots.txt | `http://ufcstats.com/robots.txt` returned **HTTP 404** (no robots rules). By the usual convention that means crawling isn't disallowed, so collection went ahead. |
| 1b. Event list | **blocked** (see below). Stopped here. |
| 2. Re-collect the last 5 known events and diff | not run: no pages could be fetched |
| 3. Merge, data checks, `src/refresh_data.py` with `--dry-run`, README | not done: stopped at the block |
| 4. Rebuild, retrain, out-of-sample check, walk-forward, experiments.csv, app banner | not done: no new data. The model, metrics, charts, README numbers and app banner are unchanged. |
| 5. Full test suite | not run. The only code change is the new, unused `src/ufcstats.py`, so nothing that the tests cover changed. |

## The block

The request for `http://ufcstats.com/statistics/events/completed?page=all` went
out with a User-Agent saying it is a personal research script. It returned HTTP
200, but the body was a 3 KB page titled "Loading…" that says "Checking your
browser…" and "This site requires JavaScript". The page runs a SHA-256
proof-of-work loop and POSTs the answer to `/__c` before the real page will load.

This is a bot check: the site is deliberately keeping automated clients out.
Solving it in code, faking a browser, or using a headless browser would all be
working around the block, which the safety rules forbid. None of these were
attempted.

The site was contacted 3 times in all, each more than 2.5 seconds apart: once
for robots.txt, then once each for the events page (the first fetch and the
confirmation after the fix below). There was no rate limiting; the challenge
appears on the very first content request.

**Odd but worth knowing:** the Kaggle dataset's own `scrape_error.csv` has
timestamps from **11 Aug 2026**. The same site was scrapable then, so this
protection is new since August.

## Left on the branch

- `src/ufcstats.py`: the polite fetcher. It keeps at least 2.5 s between
  requests, sends a research User-Agent, and caches pages under
  `data/raw/ufcstats_cache/`, which is already git-ignored because `data/raw/`
  is. It stops on HTTP 401/403/451, on more than 5 rate-limit answers in a row,
  and on a bot-check page. It also has a small HTML tree builder, because no
  HTML parser library is installed. The challenge page that was first fetched
  got cached before the check existed; it has been deleted, and the check now
  stops before anything is cached. There are no page parsers yet, because no
  real page was ever seen.

## Judgment calls

- **Stopped instead of switching sources.** Other sites that publish UFC results
  (Wikipedia, Sherdog, Tapology, ufc.com) would give different fighter IDs and a
  different schema, so the rows wouldn't match "the same schema as the existing
  raw files, with matching fighter IDs". Some of them also have their own bot
  protection. This change of plan is yours to decide, not mine.
- **Did not install packages.** `bs4`/`lxml` would have been added to
  `requirements.txt`. They aren't needed until real pages can be fetched.

## Ways forward (your call)

1. **Kaggle (easiest).** Install the CLI (`pip install kaggle`), put your API
   token in `%USERPROFILE%\.kaggle\kaggle.json`, then check for a newer version:
   `kaggle datasets files neelagiriaditya/ufc-datasets-1994-2025`. A new version
   comes with the same schema and IDs, so steps 2–5 can run directly from it.
2. **ufcstats.com in a real browser.** If the challenge goes away, or the site
   offers an approved way to get the data, re-run this task. The fetcher is ready
   and will report the block again if it is still there.
3. **Another source.** This needs an ID-matching step (names, dates and opponents
   to ufcstats IDs) and has a higher risk of mismatches. It would need its own
   validation against the last 5 known events.

## Offline refresh tool: notes (26 Nov 2026)

### Replay result (the test's own run, temporary folders only)

The current raw data was cut off after 2026-03-31; the last event in the cut-off
copy is 28 Mar 2026. The full current raw data was then used as the "new
download". The refresh found **19 events (17 UFC), 230 fights (210 at UFC
events), 63 new fighters, 4 Apr – 8 Aug 2026**. It found 0 differences in known
rows and all data checks passed. The rebuilt `fights.csv`, `fighters.csv`,
`features.csv`, `metrics.json` and README came out **byte-identical** to the
current ones. Hashes of the real raw, processed, model and README files are the
same before and after the tests.

Out of sample on that replay (trained on 8,187 fights up to 28 Mar 2026):

| | Fights | Accuracy | Log loss | Brier |
|---|---:|---:|---:|---:|
| Current model (Glicko) | 207 | 63.3% | 0.6359 | 0.2228 |
| Old Elo model (elo_k64) | 207 | 60.9% | 0.6348 | 0.2226 |
| Pick the higher Glicko rating | 207 | 59.4% | – | – |
| Coin flip | 207 | 50.0% | 0.6931 | 0.2500 |

This is only 207 fights. The old Elo model's log loss is very slightly lower
here (by 0.001), even though its accuracy is lower. That is well within noise
for a sample this size, and it isn't a reason to revisit the Glicko promotion,
which was decided on 2,357 walk-forward fights. It's worth watching in real
refreshes, though.

### Judgment calls

- **Fighter profiles.** `fighter.csv` mixes fixed details (name, height, reach,
  stance, date of birth) with career averages scraped on the download date
  (slpm, td_avg, …, plus weight and nickname). The career averages must change
  for every active fighter, so they're only counted. The fixed details must
  match. A blank being filled in, such as a newly known reach, is allowed and
  listed; any other change stops the refresh.
- **master.csv and scrape_error.csv.** Their columns are checked and they're
  copied over, but their rows aren't compared. `clean.py` doesn't read them:
  master.csv repeats fight.csv and the fighter snapshot, and scrape_error.csv is
  the scraper's log. master.csv is still checked for duplicate fight_ids.
- **Same-night rule.** 42 nights already in the data have a fighter in two
  fights. These are early tournaments; the last UFC one was in 1999 and the last
  of any promotion on 31 Dec 2011. A blanket rule would always fail, so a
  double fails only if it involves a fight that isn't already in the old data.
- **The "finish round after the last scheduled round" check** first flagged 4
  PRIDE fights with `Unlimited Rnd (15)`. The number there is the round length,
  not a round count, so the data was fine and the check was wrong. Unlimited
  formats are now skipped.
- **"New" fights** are fights at events dated after the old last date, counting
  every promotion in the raw files (DWCS, etc.); the UFC subset is reported
  separately. A new fight at an old-dated event, such as a late correction,
  stops the refresh rather than being slipped in.
- **Higher-rated baseline.** "Always pick the higher Glicko rating" is a hard
  pick, so it has an accuracy but no meaningful log loss or Brier score (a
  confident wrong pick has infinite log loss). Ties count as a coin flip, as in
  train.py's pick baselines. A coin-flip row was added for scale.
- **Not automated:** the walk-forward headline numbers in the README and in the
  app's `WALK_FORWARD` constant ("Jan 2022 – Aug 2026"). The tool prints a
  reminder to run `python src/evaluate.py` and update them by hand. The app's
  "Fight data through" banner was already computed from the data.
- **Pipeline change.** `clean.py`, `features.py` and `train.py` now take their
  folders as optional arguments, so the refresh and its tests can run on
  temporary folders. The defaults are unchanged, and a rebuild with them is
  byte-identical to the committed processed files.
- **Odd: test speed varied a lot.** The first run of the new test file took 15
  minutes. A rerun took 2 minutes, with no code change in between, apart from
  speeding up one check from 52 s to 2 s. Earlier, the full suite also ranged
  from 9½ to 20 minutes, so the machine's load seems to vary.
