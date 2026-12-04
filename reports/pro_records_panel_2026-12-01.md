# Pre-UFC records on the Fight card tab, 1 Dec 2026

**What changed:** the Fight card tab now shows a small **"Before the UFC"** panel for
newcomers. These are fighters with 2 or fewer UFC fights before the "Stats as of" date,
and names that aren't in our data at all.
- **What the panel shows:** pro record before the UFC, finish rate, a Contender Series
  flag, the last bout date and the last five bouts.
- **Label:** "Shown for information. Not used in the prediction."
- **Source:** the panel reads only a local cache (`data/pro_history_raw/`). The app never
  calls the API.

**Not changed:** the model, the predictions, `models/`, the journal, the frozen
preregistration and `src/retest_after_refresh.py`. A test runs the same card with and
without the cache and checks that the predictions table is identical.

## Files

| File | What it does |
|---|---|
| `src/pro_records.py` | `clean()`, the dedupe rule, `summary()`, `load_cached()` (cache only), `fetch_missing()`, plus the card helpers `card_fighters()` and `panel()` |
| `src/fetch_card_records.py` | `python src\fetch_card_records.py "Name 1" "Name 2" ... [--usage-at-end]` |
| `app.py` | `before_ufc_panels()` on the Fight card tab. `UFC_PRO_HISTORY_DIR` can point it at another cache folder; the tests use this. |
| `tests/test_pro_records.py` | 53 tests (see below) |
| `.gitignore` | adds `data/pro_history_raw/`: the API terms forbid redistributing raw data |
| `reports/pro_records_fetch_log.csv` | every API request: name, slug, status, time (UTC). Never the key or headers. |

## Cleaning rules (from `reports/api_coverage_test_2026-12-01.md`)

- **Kept:** `sport = mma`, `competition_level = pro`, and a win, loss or draw.
- **Dropped:** no-contests (`unknown` or `no_contest`), cancelled and upcoming bouts,
  amateur and exhibition bouts, and other sports.
- **Contender Series:** `event_slug` starts `ufc-dwcs-`, or the event name says "Contender
  Series". These bouts are counted as pre-UFC and also counted separately.
- **TUF house fights:** "The Ultimate Fighter" events with no event slug and no "Finale"
  in the name are flagged and left out of counts. TUF Finales are real UFC events.
- **The pre-UFC window** ends at the earliest of three dates:
  - the "Stats as of" date, so the panel shows nothing from after it;
  - the first UFC fight in our data;
  - the first UFC bout in the API data.
- **Dedupe:** two rows are the same bout when all of these hold:
  - the dates are within 1 day;
  - the result is the same;
  - the opponent names match after lowercasing, removing accents and sorting the words
    ("Kai Tang" = "Tang Kai"), or after removing the spaces ("SuYoung You" =
    "Su Young You").

  The API's own copy is kept. Rows are never deduped on date and event alone, so all of a
  one-night tournament's bouts stay.
- **Finish rate:** KO, TKO or submission wins as a share of wins. Decisions and DQs don't
  count as finishes.

**Known gaps:**
- **One duplicate the name rule misses:** King Green's "James Reese" / "JP Reese". His
  panel would show 20-5, not 19-5. He has 32 UFC fights, so he never gets a panel.
- **A correction to the coverage report:** the old TUF house fights (Magny 2012, Johnson
  2010) are labelled **exhibition** in the API, not pro as that report said. They are
  dropped as exhibitions, and the TUF rule only guards against pro-labelled ones.

## Tests

The hand-made fixture holds:
- a reversed-name duplicate dated a day apart;
- a one-night tournament with 3 bouts;
- a pro-labelled TUF house fight;
- a DWCS bout;
- two no-contests;
- cancelled, amateur, exhibition and kickboxing rows;
- a UFC debut and an upcoming bout.

The tests also cover:
- **Fetcher, on a fake API:**
  - cached fighters are never requested;
  - a slug miss spends exactly one search call;
  - no exact search match means "not found";
  - 429, 401, 403, 500 and 503 each stop at once, with no retry;
  - the hard cap holds;
  - requests are spaced at least 7 seconds apart, within a run and across runs (through
    the log);
  - with no key, no request is made;
  - the key never appears in the log or the output.
- **Command line:**
  - only fighters with 2 or fewer UFC fights are fetched;
  - it stops if fewer than 50 requests are left;
  - when nothing is missing, it makes no request.
- **Card panel:**
  - which fighters get a panel;
  - skipped and picked names;
  - nothing is shown for an uncached fighter.
- **Guards:**
  - `app.py` contains no fetch code;
  - no model module imports `pro_records`;
  - the raw folder is git-ignored.
- **App, on real data:**
  - panels appear for a 1-fight fighter and for a name not in our data;
  - there is no panel for a veteran;
  - the "names need attention" behaviour for the unknown name is unchanged;
  - **the predictions table is identical with and without the cache.**

**Full suite: 448 passed** (24 minutes), including the 53 new tests.

## Fetch for the Riyadh card (5 Dec 2026)

**The card:** the repo has no full card list. These 6 bouts come from the cached
histories' "upcoming" rows for 5 Dec 2026 (UFC Fight Night: Adesanya vs Magomedov).
Other bouts on the card, if any, aren't listed anywhere in the repo, so they weren't
checked.

**Step 1:** the 29 histories saved by the coverage test were copied into the cache. The
30th file was the 429 body. No fighter was requested again.

| Fighter | UFC fights in our data | Action |
|---|---:|---|
| Israel Adesanya, Shara Magomedov, Ian Machado Garry | many | not needed (more than 2) |
| Mairon Santos | 4 | not needed (more than 2); already cached anyway |
| Uran Satybaldiev | 2 | already cached, not requested |
| Akbar Abdullaev, Ivan Gnizditskiy, Modestino Rodrigues | 0 (not in the app's fighter list) | already cached |
| Mehemmedeli Osmanli | not in our data | already cached |
| Matthieu Duclos | 1 | already cached |
| **Pavel Andrusca** | 1 | **fetched** (200) |
| **Yaroslav Amosov** | 2 | **fetched** (200) |

**Requests: 4 of the 40 allowed:**
- `/v1/usage` at the start: 35 used, 65 left, so the 50-left rule passed;
- 2 history calls;
- `/v1/usage` at the end;
- about 8 seconds apart, all 200, with no slug misses and no search calls.

**`/v1/usage` at the end: 38 of 100 used, 62 left for December** (resets 1 Jan 2027).

**What the card panels show:** all eight newcomers on the card got a panel. Their pre-UFC
records ranged from 7 to 29 bouts, with finish rates from 71% to 100%; three had fought
on the Contender Series. (The per-fighter table is left out of this public copy: it was
derived from the provider's data, which the terms forbid redistributing.)

These records are shown for information only and don't change any probability.

## Not in the commit

- **Raw responses:** `data/pro_history_raw/`, 32 files, is git-ignored. I checked that
  none was staged.
- **No push.**
