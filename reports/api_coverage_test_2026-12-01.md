# API coverage test: MMA Calendar Fight Data API, 1 Dec 2026

**Question:** can `api.ufcalendar.com` give dated pro-MMA histories (including pre-UFC
regional and Contender Series bouts) for our fighters?

**Short answer: yes, for all 30 fighters measured.**
- **Every one of the 30** returned a dated, bout-by-bout pre-UFC pro record with opponent
  and result: **340 pre-UFC bouts**, all with full fields. Our data holds 14 of them.
- **Debutants and newcomers are covered as well as the established names.** The median is
  11.5 pre-UFC bouts for the 10 recent debutants, 11 for the 9 Riyadh fighters and 12 for
  the 11 long-career fighters. No sign of famous-fighter bias in pro MMA coverage.
- **Contender Series is covered, including the 2026 season our data lacks.** There are 11
  DWCS bouts across the 30. Our data has 6. The 5 missing are all from 2026 (Abdullaev,
  Rodrigues, Degli, Lorenco and Lorenz's second).
- **Every UFC bout in our data was found**, within one day.
- **Hand check: 5 of 5 agree.** The API's pro records for the five fighters checked match
  the records in the earlier audit. Those records came from search-result summaries, not
  fetched pages (see §2–3).
- **The terms appear to allow** storing the data locally and training our own model. They
  forbid passing on the raw data.
- **Main import work:** removing duplicates (10 found, some with names in reversed order),
  filtering 185 cancelled bouts and non-MMA rows, and flagging TUF house fights. (These
  turned out to be labelled as exhibitions, not pro: see `reports/pro_records_panel_2026-12-01.md`.)

## How this test was run

The run took two sittings on 1 Dec 2026:
- **First sitting:** 11 fighters, then stopped on a 429. My 3-second gap was 20 requests a
  minute, and the free plan allows 10. The report was committed at that point (9db2a8a).
- **Second sitting:** the other 19 fighters at about 8-second gaps, then a closing
  `/v1/usage`. All returned 200. The computer then restarted before the analysis was
  written up.
- **After the restart:** I checked the saved responses and found nothing left to fetch.
  I made one more `/v1/usage` call, as asked, and then did the analysis and the hand check.
  No fighter was requested twice, apart from Alik Lorenz, whose first request got the 429.

**Read-only:**
- Nothing under `models/`, `data/`, `reports/walk_forward.json`, the preregistrations or
  the journal was touched.
- No model was fitted or compared, and `src/retest_after_refresh.py` was not run.
- API responses were saved only to the session scratchpad, outside the project.

**Key handling:** the key was read from `UFCAL_API_KEY` inside the request script. Only its
presence was checked. The key and the request headers were never printed or saved.

**Requests: 35 counted against the 56 allowed.** The server counts 34, because #1 never
left this machine.

| # | Request | Result |
|---|---|---|
| 1 | `/v1/usage` | **Never left this machine.** Git Bash turned the path into a Windows path, giving an invalid URL. Counted anyway, to be safe. |
| 2 | `/v1/usage` | 200: plan `free`, `requests_used: 1`, `requests_limit: 100`, `rpm_limit: 10` |
| 3–13 | `/v1/fighters/{slug}/history` for 11 fighters | 200 each (3-second gaps) |
| 14 | `/v1/fighters/alik-lorenz/history` | **429 `rate_limited`**: "Per-minute limit of 10 requests reached for the free plan". Stopped, no retry. |
| 15–33 | `/v1/fighters/{slug}/history` for the other 19 fighters | 200 each (about 8-second gaps) |
| 34 | `/v1/usage` | 200: `requests_used: 33` |
| 35 | `/v1/usage` (after the restart) | 200: **`requests_used: 34` of 100, so 66 left for December**. Resets 1 Jan 2027. |

The server's count shows that **the 429 counted against the quota**: #2 to #35 is 34
requests, and the server reports 34.

**Slugs:** no search calls were needed. All 30 guessed slugs (e.g. `king-green`,
`mehemmedeli-osmanli`) resolved. **Identity check:** every UFC bout our data holds for each
fighter matched an API bout within one day.

## 1. Terms of service and usage rules

**Sources:**
- [Developers page](https://www.ufcalendar.com/developers)
- [API terms](https://www.ufcalendar.com/developers/terms), "Last updated: 26 November 2026"

Both pages were fetched. Neither is on the metered API host.

| Topic | Quote |
|---|---|
| Storing the data | "Store it with no limit on amount or time" |
| Analytics / ML | "Train your own models on it and publish or sell what they produce" |
| Redistribution (prohibited) | "resell, sublicense, or redistribute the raw dataset or substantial portions of it" |
| Rate limits (prohibited) | "circumvent rate limits, quotas, or key checks, or rotate keys/accounts" |
| Quotas | "Quotas are hard caps per calendar month (UTC)" |
| Data provenance | "compiled from publicly accessible sources and is not an official or rights-cleared feed" |

**Verdict:**
- **Storing the data locally and training our own model on it appear allowed, on every
  plan, including free.**
- **Not allowed:** passing on the raw data, e.g. committing the history rows into a
  public repo as a dataset, or publishing a dump.
- **Caveat:** the provider says the data is compiled from public sources and is not
  rights-cleared. The pre-UFC rows are tagged `source_slug: "public-records"`. The licence
  is the provider's promise, not a rights-cleared chain back to the original record
  keepers.

**Plans (developers page):**

| Plan | Price | Requests a month | Per minute |
|---|---|---:|---:|
| Free | $0 | 100 | 10 |
| Hobby | $19/mo | 30,000 | 60 |
| Pro | $49/mo | 200,000 | 300 |
| Business | $149/mo | 1,000,000 | 600 |

The terms (§3) say accounts made before 11 Nov 2026 keep 1,000 free requests. Your key
reports 100, so that clause doesn't apply to it.

## 2–3. Results per fighter (30 of 30 measured)

**What the history endpoint returns:**
- Every bout the fighter has had: pro, amateur and exhibition, in every sport (kickboxing,
  boxing, grappling…), including cancelled and upcoming bouts.
- Each row has `date`, `opponent_name`/`opponent_slug`, `result`, `method`, `round`,
  `time`, `event_name`, `event_slug`, `org_slug`, `sport`, `competition_level`, `status`
  and `source_slug`.
- **Contender Series bouts carry `org_slug: "ufc"`**, with `event_slug` starting
  `ufc-dwcs-`. They must be split from UFC bouts by event, not by org.

**What I counted:**
- Only `sport = mma`, `competition_level = pro`, and status win, loss or draw.
- Duplicates removed: a bout listed twice within one day with the same result and a
  matching opponent name (see the data-quality notes).

**Definitions:**
- **"Pre-UFC"** means pro MMA bouts, including Contender Series, dated before the
  fighter's first UFC bout **in our data**, outside UFC events. Four fighters have no UFC
  bout in our data:
  - Abdullaev, Gnizditskiy and Rodrigues have no UFC bout yet, so their cut-off is the
    Riyadh card on 5 Dec 2026.
  - Osmanli isn't in our data at all. His cut-off is his API UFC debut, 26 Sep 2026.
- **"Fields OK"** means the bout has a date, an opponent and a win, loss or draw result.
- **"Pro record"** is all deduped pro MMA bouts up to 1 Dec 2026.

*The per-fighter table from the original test is left out of this public copy: it was
derived from the provider's data, which the terms forbid redistributing. The findings, in
words:*

- **All 30 fighters** returned a dated pre-UFC pro record with full fields (date, opponent,
  result): 340 pre-UFC bouts in all. Our data held 14 of them.
- **By group** (median pre-UFC bouts, smallest): long-career fighters 12 (4), recent
  debutants 11.5 (7), Riyadh newcomers 11 (7). Total bouts: 124, 119 and 97.
- **Contender Series:** 0, 8 and 3 bouts in the three groups.
- **UFC bouts:** the API matched every UFC bout in our data; it stores no-contests as
  `status: unknown`.
- **Pro records to date** ranged from a 6-2 debutant to fighters with more than 50 pro
  bouts; the oldest pro bout returned was from September 2004.

Israel Adesanya is on the Riyadh card too, but is counted only once, with the long-career
group.

**Against our data:**
- **UFC bouts:** the API matches every UFC bout we hold, within a day. The "(+1 NC)" rows
  are no-contests, which the API stores as `status: unknown`.
- **Pre-UFC bouts:** we hold 14 pre-UFC fights for these 30 fighters (Strikeforce, WEC,
  Affliction and Contender Series). The API gives 340, and includes all 14.
- **Contender Series:**
  - Our data holds 6 of the API's 11 DWCS bouts: Lorenz's 2025 bout, Sanches, Calderon,
    Jourdain, Chovancek and Duclos.
  - The 5 we lack are all from the 2026 season, which the earlier audit found missing from
    our data: Abdullaev (DWCS 92), Rodrigues (90), Lorenco (90), Degli (93) and Lorenz's
    second (88).
  - The API missed no DWCS bout that we hold.
- **Non-UFC major promotions** also appear as native, well-labelled rows, e.g. Abdullaev's
  5 ONE Championship bouts and Szabova's 2 OKTAGON bouts.

**Hand check against the earlier audit (5 of 5 agree):**

For each of the five fighters with records in the earlier audit, the API's pro win-loss
total matched the audit's figure (for one fighter the audit's sources disagreed, and the
API fell inside their range). In one case, a loss the audit had seen outside the fighter's
pro record was in the API as an amateur bout, as it should be.

**Limits of this check:**
- The audit's figures came from **search-result summaries** of ESPN, Tapology, Sherdog and
  Fight Matrix pages. The audit didn't fetch those pages, and I didn't either.
- So this check compares **win-loss totals**, not bout-by-bout dates and opponents.
- It is still an independent check: the totals come from other sites, not from this API.
- The earlier substitute check (Adesanya 11-0, Oliveira 12-0, Holloway 4-0, Barboza 6-0,
  from widely reported debut records) also still agrees.

**Data-quality notes:**
- **Duplicates across sources: 10 in 30 fighters.** The same bout appears once from the
  API's own data and once from public records:
  - **Same name:** Adesanya's UFC 259 ("Błachowicz" spelled two ways), Stephens vs Doo Ho
    Choi, Magny vs Li Jingliang, Magomedov vs Oleksiejczuk, and Osmanli's UFC debut.
  - **Name differs:** King Green's "James Reese" and "JP Reese", and Chovancek's
    "SuYoung You" and "Su Young You".
  - **Name in reversed order:** Abdullaev's "Ho Taek Oh" / "Oh Ho Taek" and "Kai Tang" /
    "Tang Kai", and Machado Garry's "Song Kenan" / "Kenan Song". Without a rule for these,
    Abdullaev reads 16-0 instead of 14-0.
  - **Any import must dedupe** on a date within one day, the same result, and a fuzzy
    opponent-name match that ignores word order.
- **Not duplicates:** one-night tournaments list several real bouts on the same date and
  event, e.g. Abdullaev's 3 wins at WEF Selection 42 and Oliveira's 2 at Predador FC.
  Deduping on date and event alone would wrongly delete them.
- **Dates off by one day:** some of the API's own dates are a day off from the public
  records, and from ours (e.g. UFC 71, 123 and 125, ONE Fight Night 8 and 27). That is
  probably a timezone effect. Join with a ±1 day tolerance.
- **The Ultimate Fighter house fights:**
  - Older ones (Magny 2012, Johnson 2010) appear as **pro** MMA rows dated during filming.
    Officially they are exhibitions, so they need their own rule.
  - Osmanli's 2026 TUF 34 bouts are correctly labelled **exhibition**.
- **Noise to filter:**
  - 185 cancelled bouts across the 30 fighters.
  - Amateur and exhibition MMA bouts, which are labelled.
  - Kickboxing, boxing, Muay Thai and grappling bouts (e.g. Adesanya has 52 non-MMA rows,
    Chopurov 39 MMA rows outside the pro count).
- **Regional events are sometimes generic placeholders**, e.g. "Missouri Regional" or
  "Mexico Regional". The bout is dated, but the promotion is unknown.
  - Long-career fighters: 37 such pre-UFC rows.
  - Newer fighters: 1 (Gnizditskiy).

## 4. Completeness, oldest bout, and famous-fighter bias

- **Pre-UFC history that looks complete: 30 of 30.**
  - Every fighter had at least 4 pre-UFC pro bouts, every one with full fields.
  - Each fighter's pre-UFC count is consistent with their known record where one was
    available (the 9 hand-checked or widely reported records above).
  - This is a check on totals and fields. It can't prove that no bout is missing.
- **Oldest bout returned:**
  - Pro MMA: **25 Sep 2004** (Dos Anjos).
  - Any MMA row: an amateur bout, 16 Jan 2004 (Stephens).
  - The newer fighters' histories start between 2016 (Jourdain) and 2023 (Chopurov,
    Stiller), matching how recently they turned pro.
- **Famous-fighter bias: not seen in pro MMA bouts.**

  | Group | Fighters | Pre-UFC bouts, median (min) | Fields OK | Generic placeholder events |
  |---|---:|---|---:|---:|
  | Long-career | 11 | 12 (4) | 100% | 37 |
  | Recent debutants | 10 | 11.5 (7) | 100% | 0 |
  | Riyadh newcomers | 9 | 11 (7) | 100% | 1 |

  - The four Riyadh fighters our data has 0 fights for (Abdullaev, Gnizditskiy, Osmanli and
    Rodrigues) get full histories of 7 to 14 bouts.
  - **Where depth does differ:** famous fighters have far more amateur, kickboxing and
    cancelled-bout rows. That doesn't affect a pro-MMA feature.
  - Newer fighters' records are **cleaner** (fewer placeholder events), probably because
    recent regional events are better documented.
- **Leakage risks from the earlier audit still apply:**
  - The history is a current snapshot, with no "as known on" date per row.
  - Rows can be re-labelled after the fact (pro, amateur or exhibition), as the TUF rows
    show.
  - Each fight's features may use only bouts dated before it.

## 5. Size of the full job (not run)

| Layer | Requests | Plan needed | Time at a polite 1 per 3 s (Hobby/Pro) |
|---|---:|---|---|
| Histories for all 2,773 fighters (1 each, plus about 10% search calls for slugs that miss) | **about 3,000–3,100** | **Hobby** ($19, 30,000 a month, 60 a minute): fits in one month | **about 2.5 hours** |
| Plus opponents' histories, to rate pre-UFC opposition (about 10–20 unique opponents per fighter; rows already carry `opponent_slug`) | about 20,000–40,000 more | Hobby over 1–2 months, or **Pro** ($49, 200,000 a month) in one | **about 17–33 hours** |
| On the free plan (100 a month, 66 left for December) | — | — | about 30 months for the first layer alone. Not workable. |

- **No bulk export:** the terms say there is none, so one request per fighter is the
  floor.
- **Keeping it current:** about 150 new signings a year, plus refreshes, is a few hundred
  requests a month.
- **Slug misses:** 0 of 30 here, so the 10% allowance for search calls is probably
  generous.

## Suggested next step (needs your OK)

The coverage question is answered: the API covers debutants, newcomers and the Contender
Series as well as it covers famous fighters. What's left is a decision, not a test:
1. **Decide whether a pre-UFC feature is worth $19 for one month on Hobby.** That would
   fetch all 2,773 histories. Opponents' histories can wait.
2. **Before any import, write the rules as a preregistration:**
   - the dedupe rule above;
   - splitting DWCS from UFC by `event_slug`;
   - excluding TUF house fights;
   - using only bouts dated before each fight.
3. **Keep the raw rows out of the public repo:** the terms forbid redistributing them.
   Only derived features should be committed.
