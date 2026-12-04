# Second data source: Greco1899/scrape_ufc_stats

Date: 2026-11-28. Source: the public GitHub repo
[Greco1899/scrape_ufc_stats](https://github.com/Greco1899/scrape_ufc_stats), shallow
clone at commit `35c0f22` (22 Nov 2026, "data refresh"). It was saved outside the
project and only its six CSVs were read. Nothing was scraped, and none of its code
was run. Its data runs from UFC 2 (11 Mar 1994) to 21 Nov 2026.

Code: `src/adapt_greco.py` (adapter), tests in `tests/test_adapt_greco.py`
(synthetic files only). **No real refresh was run.** `data/raw`, `data/processed`,
the model, the metrics and the app are unchanged; their file hashes were checked
before and after.

## 1. Comparison with our Kaggle data (fights up to 8 Aug 2026)

### Matched by event name, date and the two fighters' names

| | Fights |
|---|---|
| Greco, up to 8 Aug 2026 | 8,820 |
| Kaggle `data/raw`, up to 8 Aug 2026 | 11,441 |
| … of which at UFC events (what `clean.py` keeps) | 8,819 |
| Matched | 8,809 (2 of these are a mix-up, see below) |
| Kaggle UFC fights with no Greco match | 21 |
| Greco fights with no Kaggle match | 13 |

- **The 2,622 Kaggle-only non-UFC fights** (PRIDE, Strikeforce, WEC, …) are
  other promotions that Greco doesn't include. `clean.py` drops them anyway.
- **Of the 21 Kaggle-only UFC fights:**
  - 8 are UFC 1 (12 Nov 1993), which Greco doesn't have.
  - 13 are spelling differences of the same fights, and are the 13 "Greco-only"
    fights. Both sources give them the same ufcstats fight id. Examples: "Magomed
    Bibulatov" vs "Bibulatov Magomed", "Kai Kamaka III" vs "Kai Kamaka", "Rafael
    Cerqueira" vs "Rafael Cerquiera", "Patricio Pitbull" vs "Patricio Freire".
- **Fight ids:** Greco's URLs carry the same ids as Kaggle. 99.98% of matched
  fights share an id, and the exception is the mix-up below.
- **The mix-up:** Kazushi Sakuraba vs Marcus Silveira was fought twice on the same
  night (UFC Ultimate Japan, 1997), so matching by names crosses the two fights.

Agreement on the matched fights:

| Field | Agreement | Differences |
|---|---|---|
| Result (winner, draw, no contest) | 99.97% | 3: the Sakuraba mix-up (2) and 1 real one (below) |
| Method | 99.97% | the same 3 |
| Finish round | 100% | – |
| Finish time | 99.98% | the Sakuraba mix-up |
| Time format (scheduled rounds) | 100% | – |
| Title fight | 99.89% | see the id-based table |
| Weight class | 99.81% | naming (Road to UFC, Superfight), handled by the adapter |
| Referee | 99.56% | blanks and spellings |
| Details (raw text) | 50.9% | formatting only: Greco joins lines without a space |
| Round-by-round strikes, takedowns, knockdowns, subs, reversals, control (41,392 round-corner rows) | 100% of rows present in both; every value equal except the Sakuraba mix-up | – |

### Matched by fight id (the adapter's way, 8,769 fights whose fighters could be identified)

| Field | Differences | Agreement |
|---|---|---|
| Red and blue fighter ids | 0 | 100% |
| Winner, result, method | 1 | 99.99% |
| Round, time, time format | 0 | 100% |
| Weight class | 3 | 99.97% |
| Title fight | 3 | 99.97% |
| Referee | 38 | 99.57% |
| Details (whitespace ignored) | 398 | 95.46% |
| Round stats (20,603 rows, every cell) | 0 | 100% |

### Worst mismatches

1. **Ode Osbourne vs Alibi Idiris** (UFC Fight Night: Strickland vs. Hernandez,
   21 Feb 2026). Kaggle: no contest, "Overturned", details "Failed Drug Test by
   Idiris". Greco: a unanimous decision win for Idiris, with no overturn note.
   Greco still has the original result.
2. **Three Road to UFC 4 bouts** at UFC 325 (Jan 2026). Kaggle: "Road to 4 …
   Tournament" title bouts. Greco: plain Lightweight, Featherweight and
   Bantamweight bouts.
3. **Sakuraba vs Silveira** (1997): only a mix-up from matching by names; by
   fight id it agrees.

Result agreement is far above the 99% threshold, so the adapter was written.

## 2. The adapter (`src/adapt_greco.py`)

```powershell
python src\adapt_greco.py --greco C:\path\to\greco-data --out C:\path\to\new-folder --base data\raw
python src\refresh_data.py --from C:\path\to\new-folder --dry-run
```

It writes the 7 Kaggle files (same columns and text formats) to a new, empty
folder, plus `adapt_summary.json`. It refuses to write into `data/raw`,
`data/processed` or a folder that isn't empty.

**Format differences it handles:**
- "x of y" strike, takedown and position counts become separate landed and
  attempted numbers.
- `W/L`, `L/W`, `D/D` and `NC/NC` become win (first or second fighter), draw and
  no contest.
- Dates like "November 21, 2026" and "Jul 13, 1978" become 2026-11-21 and 1978-07-13.
- Trailing spaces in event names and methods are removed.
- `--` becomes blank (Kaggle's blank for unknown control time, height and reach).
- "0.0" becomes "0".
- "UFC Interim Lightweight Title Bout" becomes Lightweight and title fight 1.
  "Championship" (the early Superfights) also counts as a title fight.
- Judges' scores get Kaggle's spacing.

**Fights listed twice:** a fight listed under both names of a renamed event
("UFC Fight Night: X" and "Noche UFC: X") is kept once (25 such listings).

**Fighter ids:** Greco's results and stats name the fighters but don't link
their ids. The adapter gets an id from the name in `ufc_fighter_tott.csv`,
ignoring case, accents, hyphens and full stops. With `--base`, it also uses
Greco's own spelling in fights the base already has, which taught it 15 names
such as "Waldo Cortes Acosta". A name with no id, or with more than one, is
never guessed: the fight is left out and listed in the summary.

**Why `--base`:** `refresh_data.py` requires every row it already knows to be
unchanged. Greco can't supply all of them:
- the 2,622 non-UFC fights and UFC 1;
- the 2,409 bonuses;
- the scrape-error log;
- the fighters' career snapshots;
- fighter details for 1,847 fighters who only fought outside the UFC.

With `--base data\raw` (read only), every base row is copied exactly and Greco
only adds what the base doesn't have. Greco's versions of the known fights are
still compared with the base, and the differences go into `adapt_summary.json`.
They are the id-based numbers above.

**Columns it can't fill (left blank):**
- `fighter.csv`: slpm, str_acc, sapm, str_def, td_avg, td_acc, td_def, sub_avg
  (career snapshots).
- `fighter_bonus.csv`: everything (Greco has no bonus data).
- `master.csv`: bonuses and the fighters' career columns.
- `scrape_error.csv`: everything.

Downstream, none of these is read by `clean.py`, `features.py` or the model.
The career columns are snapshots that `refresh_data.py` counts but doesn't
compare. `refresh_data.py` does compare bonuses, but with `--base` the known
bonuses are copied from the base. New fights simply have no bonuses, and
bonuses aren't used anywhere downstream.

**Fighter details for new fighters:** height, reach, stance and date of birth
come from `ufc_fighter_tott.csv`. For the 16 new fighters in this download,
Greco has `--` for every height and reach and for 15 of the 16 stances, and is
missing 1 date of birth. They are written blank. Downstream, `clean.py` reads
them as unknown, the model treats an unknown difference as "no difference",
and the app shows "–" with its "reach unknown" note.

## 3. Dry run with `--base data\raw` (full report)

```
Known rows compared: 0 substantive and 0 trivial differences; 0 blank fighter details filled in; 0 fighters' career snapshot columns changed (expected).
New: 15 events (15 UFC), 183 fights (183 at UFC events), 16 new fighters, 15 Aug 2026 to 21 Nov 2026.
Note: 42 nights already in the old data have a fighter in two fights (early tournaments, last one 2011-12-31); allowed.
Note: 6 names are shared by more than one fighter: Bruno Silva (2 ids); Jean Silva (2 ids); Joey Gomez (2 ids); Michael McDonald (2 ids); Mike Davis (2 ids); Victor Valenzuela (2 ids)
Data checks passed.

Out of sample: trained on 8,394 fights up to 08 Aug 2026, scored 181 decided new fights (small sample):
| | Fights | Accuracy | Log loss | Brier |
|---|---:|---:|---:|---:|
| Current model (Glicko) | 181 | 59.7% | 0.6720 | 0.2377 |
| Old Elo model (elo_k64) | 181 | 56.9% | 0.6700 | 0.2375 |
| Pick the higher Glicko rating | 181 | 51.1% | – | – |
| Coin flip | 181 | 50.0% | 0.6931 | 0.2500 |

Dry run: nothing was changed.
```

**What a real refresh would change:** it would add 15 events, 183 fights and 16
new fighters (15 Aug to 21 Nov 2026), back up and replace `data/raw`, rebuild
`data/processed`, retrain the model and update the README's "data through" lines.
It was **not** run.

**Out-of-sample check:** 181 decided fights is a small sample. The current model
scored 59.7% and 0.672, below its walk-forward 63.7% and 0.637. The old Elo
model's log loss was about the same (0.670). Treat this as a rough check only.

### Dry run of the pure conversion (no `--base`)

It stops at the known-rows check, and nothing is changed: `REFRESH STOPPED`,
12,705 known rows differ. Almost all of these are rows Greco doesn't have:

| Rows | What |
|---|---|
| 4,594 | round rows of fights Greco lacks |
| 2,701 | fights Greco lacks (non-UFC events, UFC 1, the fights left out by name) |
| 2,409 | bonuses |
| 1,847 | fighters only in non-UFC fights |
| 476 | events Greco lacks |
| 398 | details text |
| 230 | fighter details: 66 dates of birth, 62 heights, 59 reaches, 37 stances, 6 names |
| 38 | referees |

The remaining 12 are single fields:
- 3 weight classes and 3 title flags (the Road to UFC 4 bouts);
- the Osbourne vs Idiris result (winner, result and method);
- Jose Montanha's fight (see Limitations): blue fighter id, winner, and the
  fighter id on its round row.

## Limitations

- **10 of the 193 new fights are left out**, because a fighter can't be
  identified without guessing:
  - **Name not in Greco's fighter list (8 fights):** Yousaf vs Mitchell
    (21 Nov), Klein vs Kropschot (31 Oct), Leblanc vs Galanti (17 Oct), Osmanli vs
    Akylbek and Amaya vs Black (26 Sep), King III vs Rosas (12 Sep), Lui vs Santiago
    and Ding vs Nelson (29 Aug).
  - **Shared name (2 fights):** McGhee vs Romero (3 Oct) and Jean Silva vs Delgado
    (12 Sep).

  After a real refresh those fights would be missing for good. A later Kaggle
  refresh that includes them would be stopped by `refresh_data.py`'s rule against
  new fights at already-known events.
- **Fighter ids come from names.** Without `--base`, one known fight got a
  different id from Kaggle: ufcstats has two profiles named Jose Montanha, and
  Greco's fighter list has only one. With `--base`, that name has two ids, so the
  fight is skipped instead. A new fight could still get the wrong id if a new
  fighter shares a name with someone Greco lists only once. On known fights the
  rate was 1 in about 8,800.
- **Greco can be out of date on corrections**, for example the overturned
  Osbourne vs Idiris result.
- **New fighters' details are mostly blank** (height, reach, stance), so those
  inputs count as "no difference" until a source fills them in.
- **Details text** is joined without spaces in Greco ("InjuryNeck Injury"). The
  adapter fixes the judges' scores but not the rest. It isn't used downstream.
