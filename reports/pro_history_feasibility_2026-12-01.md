# Feasibility audit: pre-UFC pro fight histories, 1 Dec 2026

**Question:** can we get dated professional MMA fight histories (all promotions, including
Dana White's Contender Series) for every UFC fighter, so that debutants can be rated?

**Short answer:** not by scraping. Every public site I checked either blocked this machine or
says, in its robots.txt or terms, that automated collection is not allowed. The realistic
routes are a licensed feed or the data we already hold. The live coverage test (item 3) could
not be run, for the reason below.

## How this audit was run, and where it stopped

**Read-only:** nothing under `models/`, `data/`, `reports/walk_forward.json` or the
preregistrations was touched. No model was fitted or compared, and
`src/retest_after_refresh.py` was not run.

**Page requests made: 2 of the 40 allowed.**
- A small fetcher enforced the budget, waited 5 seconds between requests, and stopped
  everything on a refusal.
- Request 1 was `https://www.espn.com/robots.txt`: 200 OK.
- Request 2 was `https://site.api.espn.com/robots.txt`: **403 "Access Denied"** from ESPN's
  edge network.
- The task says to stop if any site refuses, so **no further requests were made to any
  site.** No retry, no other user agent, no workaround.

Everything else in items 2 and 3 comes from about 14 searches through a search engine, which
never touched the sites themselves. **Those findings are what search results summarised, not
pages I read.** Treat the quotes in item 2 that are marked "search snippet" as needing a
check by eye before anyone relies on them.

## 1. What our own data says

Counts are from `data/processed` (UFC events only, 12 Nov 1993 to 21 Nov 2026) and, for
non-UFC events, from `data/raw`.

| | Count |
|---|---:|
| Distinct UFC fighters | **2,773** |
| UFC fights | 9,002 |
| Fights where at least one fighter had 0–2 prior UFC fights (all years) | **4,951 (55%)** |
| … since 2015 | 2,871 of 5,955 (48%) |
| … since 2024 | 670 of 1,546 (43%) |
| Fights with a UFC debutant (0 prior UFC fights), since 2024 | 276 of 1,546 (18%) |
| UFC fighters with no height / no reach / no date of birth | 43 / 680 / 104 |
| Of the 791 fighters active since 1 Dec 2024: no height / no reach / no date of birth | 22 / 22 / 1 |

Missing reach is mostly an old-era problem: only 22 of 3,092 fighter appearances since 2024
lack reach.

**Contender Series: it can be told from the data, partly.**
- `data/raw` holds 89 DWCS events, 440 fights, from 11 Jul 2017 to **14 Oct 2025**.
  `src/clean.py` already excludes them from the model on purpose.
- **437 UFC fighters** have a DWCS fight; 356 of them won it.
- Of the 791 fighters active since 1 Dec 2024, **296 (37%)** came through DWCS.
- **The 2026 season (season 10) is missing** from our data. For example, Akbar Abdullaev
  earned his contract on DWCS in September 2026, and our data has no DWCS fight for him. So
  the 37% undercounts the newest signings.

**We already hold some pre-UFC fights.**
- `data/raw` also has Strikeforce, WEC, PRIDE, DREAM, Road to UFC, EliteXC and others.
- **937 UFC fighters** have at least one such fight.
- These are a small, free, already-local slice of pre-UFC history. They come from the same
  source and format as the rest of our data, but they are big-league fights only, not the
  regional circuit.

## 2. Candidate sources

| Source | Dated per-fight history? | Reachable from this machine? | robots.txt / terms (key words) | Licence |
|---|---|---|---|---|
| **ESPN** fighter pages and public JSON API | Yes. Fight-history pages (e.g. `espn.com/mma/fighter/history/_/id/5292007/...`) show date, opponent, result, method and event, including regional fights, per search results. | `www.espn.com`: yes. **API host `site.api.espn.com`: refused (403).** | robots.txt (fetched): `User-agent: anthropic-ai` → `Disallow: /` (also GPTBot, CCBot and others). Fighter pages aren't disallowed for other agents. Terms (Disney Terms of Use): **not read**, because the stop rule fired first. The API is undocumented and has no published terms for outside use. | None. Not a dataset. |
| **Sherdog** fight finder (Evolve Media) | Yes. Full pro record with date, opponent, event, method and round, per search results. Pages exist for Abdullaev and Gnizditskiy. | **Not tested** (stop rule). | Sherdog's own terms page wasn't found by search. A sister Evolve site (GameRevolution) bars robots and spiders that send more requests than a human could; whether Sherdog's terms match is **unconfirmed**. | None. Not a dataset. |
| **Tapology** | Yes. Full pro (and amateur) bout lists with dates. Pages exist for Abdullaev and Gnizditskiy. | **Not tested** (stop rule). | Terms of Use (search snippet) list as prohibited: "data scraping the Site or any part of the Site". A **Tapology API** has its own terms dated 24 Aug 2026 (search snippet): no attempt to "systematically extract, accumulate, mirror, reconstruct, replicate" a substantial portion. | **Official API**: the only licensed route found. Price and coverage unknown. |
| **Fight Matrix** | Yes. Fighter profiles with dated records. Pages exist for Abdullaev and Gnizditskiy. The site says its full database is kept offline and only a "thin" version is online. | **Not tested** (stop rule). | No terms of use or data-use page found by search. Unknown. | None published. The operator can be emailed. |
| Kaggle "pro mma fights" (binduvr) | Yes, but **UFC, Bellator and ONE only**, scraped from Sherdog, **frozen at 11 Aug 2021**. | Not tested. Kaggle needs a login. | n/a | **No licence found** in search results. It is derived from Sherdog, so licensing is doubtful. |
| Hugging Face / GitHub `DanMcInerney/mma-ai` (PostgreSQL dump, June 2026) | Unclear: about 2,400 columns. Whether it holds regional pre-UFC fights wasn't visible. | Not tested. | n/a | **Not found** in search results. Check the repository LICENSE before any use. |
| Other GitHub / Kaggle UFC sets (rajeevw, asaniczka, grappler185 and others) | No. ufcstats.com only, the same as ours. | n/a | n/a | Various. No added value. |
| Paid scraper services (Apify Sherdog actors, Zyla "MMA Live Fighter Data") | Some return Sherdog or Tapology histories. | n/a | They resell scraping of sites whose terms forbid it. **Not recommended:** it moves the problem, it doesn't remove it. | Commercial |

## 3. Coverage test on 30 fighters: **not run live**

The stop rule fired before any fighter page was requested, so I **cannot report a measured
"fraction usable" for any outside source.** What I can report:

**(a) Search results show that pages exist.** For the named Riyadh fighters, summaries of
ESPN, Tapology, Sherdog and Fight Matrix pages listed:
- Abdullaev: 14-0;
- Gnizditskiy: 7-0, with seven dated bouts from 2018 to 2026, each with opponent and
  method;
- Osmanli: 12-1 to 13-2, depending on the site;
- Rodrigues: 8-1;
- Duclos: 11-3.

This is evidence of availability, not a count I checked.

**(b) What our own data already covers**, before each fighter's first UFC fight:

| Group | Fighters | Pre-UFC fights we already hold |
|---|---|---|
| Long-career: Jim Miller, Neil Magny, Rafael Dos Anjos, Charles Oliveira, Jeremy Stephens, Edson Barboza, Max Holloway, King Green, Dustin Poirier, Michael Johnson | 10 | 2 of 10 have any: King Green (6: Affliction, Strikeforce) and Poirier (2: WEC) |
| Recent debutants: Alik Lorenz, Samuel Sanches, Marcos Degli, Gabriel Lorenco, Carlos Calderon, Lucia Szabova, Asaf Chopurov, Louis Jourdain, Cody Chovancek, Mackenzie Stiller (debuts 17 Oct – 21 Nov 2026) | 10 | 5 of 10 have one DWCS fight. None has more. |
| Riyadh, 5 Dec 2026: Akbar Abdullaev, Ivan Gnizditskiy, Mehemmedeli Osmanli, Modestino Rodrigues, Matthieu Duclos, Mairon Santos, Uran Satybaldiev, Israel Adesanya, Shara Magomedov, Ian Machado Garry | 10 | 1 of 10 (Duclos: 1 DWCS fight). **Osmanli isn't in our data at all.** Abdullaev, Gnizditskiy and Rodrigues have profiles but 0 fights. |

Every fight we hold is dated and has an opponent and a result, so it is 100% usable. But
coverage of real pre-UFC careers is tiny: 14 fights in all, against an estimated 300 or so pre-UFC pro
fights for these 30 fighters (about 10 each; an estimate, not a count). **Our data is not a substitute for an outside source.**

## 4. Recommendation, size of the job, and leakage

**Recommendation: do not scrape any of these sites.**
- ESPN refused this machine and explicitly disallows Anthropic's crawler.
- Tapology's terms forbid scraping.
- Sherdog's and Fight Matrix's terms are unknown, which isn't permission.

In order of preference:
1. **Ask for a licensed feed.** Tapology's official API, or email Fight Matrix's operator,
   who says the full database is kept offline. Either way you get written permission and
   cleaner data. You'd need to ask about price, and whether history has dates for each
   fight.
2. **Meanwhile, use what we have, at no cost:** the DWCS, Road to UFC, WEC, Strikeforce and
   PRIDE fights already in `data/raw` (937 UFC fighters). Also add DWCS season 10 at the
   next Greco refresh, if Greco publishes it. This needs a preregistered test before it can
   change the model; nothing was tested here.
3. **For individual cards:** you reading a debutant's record on a public page and noting it
   by hand is ordinary browsing, not scraping. At about 5 debutants per card, that is a few
   minutes per event. It's useful as a note beside the prediction, not as model input.

**Size of the full job, if a permitted source were found:**
- **Fighters:** 2,773 UFC fighters, plus about 150 new signings a year.
- **First layer:** about 1 page per fighter, plus 1 to find each fighter's page, so about
  **5,500 requests**. At one request every 5 seconds that is about **8 hours**, or about 2
  evenings in polite batches.
- **Second layer:** rating a debutant well needs the strength of their pre-UFC
  **opponents**, which means those opponents' histories too. That adds roughly 10–20
  opponents per fighter, mostly unique, so **20,000–40,000 more pages**, or **30–55 hours**
  at the same pace. Only a bulk licensed export makes that realistic.

**Leakage risks** (each must be handled before any test):
- **Records are current, not as of a date.** Profile headers ("14-0", "13-2"), ranks,
  weight class, team, height and reach describe today. Only the dated per-fight rows can be
  used, and each fight's features must use only rows dated *before* that fight.
- **Records are edited after the fact.** Bouts get reclassified between pro, amateur and
  exhibition: Gnizditskiy's list shows 2015 and 2020 losses that aren't in his 7-0 pro
  record. Results get overturned, and promotions merged. A 2026 snapshot of a 2015 record
  isn't what was known in 2015.
- **Backfilling bias.** Database volunteers fill in regional fights more completely for
  fighters who later became famous. So the completeness of a debutant's history depends
  partly on how their UFC career went: that is outcome leakage, and the most dangerous one
  here.
- **Fight Matrix ranks and ratings** are computed with later results. Use only the
  underlying dated fights, never its ratings.
- **Retest set:** any new history used for fights after 21 Nov 2026 must also be as of each
  fight's date. Collecting it must not involve looking at those fights' results, so the
  retest guard stays meaningful.

## Sources (searched, not fetched, unless marked)

- [espn.com robots.txt](https://www.espn.com/robots.txt) (fetched)
- [ESPN fight history: Ivan Gnizditskiy](https://www.espn.com/mma/fighter/history/_/id/5292007/ivan-gnizditskiy)
- [Tapology Terms of Use](https://www.tapology.com/terms_of_use)
- [Tapology API Terms](https://www.tapology.com/api/terms/2026-08-24)
- [Tapology: Akbar Abdullaev](https://www.tapology.com/fightcenter/fighters/275039-akbar-abdullaev)
- [Sherdog: Akbar Abdullaev](https://www.sherdog.com/fighter/Akbar-Abdullaev-377895)
- [Sherdog cookies page (operator: Evolve Media)](https://www.sherdog.com/cookies)
- [GameRevolution terms (Evolve sister site)](https://www.gamerevolution.com/?p=835370)
- [Fight Matrix: Ivan Gnizditskiy](https://www.fightmatrix.com/fighter-profile/Ivan%20Gnizditskiy/192658/)
- [Fight Matrix: how it all works](https://www.fightmatrix.com/2014/10/13/fight-matrix-how-it-all-works-and-more/)
- [Kaggle pro mma fights (Baselight mirror)](https://baselight.app/u/kaggle/dataset/binduvr_pro_mma_fights)
- [mma-ai dataset](https://huggingface.co/datasets/DanMcInerney/mma-ai)
- [Riyadh card: Arab News](https://www.arabnews.pk/sport/adesanya-magomedov-headline-ufc-fight-night-at-riyadh-season-3006451)
- [Riyadh card: boxingnews](https://boxingnews.com/event/ufc-fight-night-adesanya-vs-magomedov-2026-12-05)
- [Osmanli: UFC athlete page](https://www.ufc.com/athlete/mehemmedeli-osmanli)
- [Rodrigues: ESPN](https://www.espn.com/mma/fighter/_/id/5364355/modestino-rodrigues)
