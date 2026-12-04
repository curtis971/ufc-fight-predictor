# Fights missing after the 29 Nov 2026 refresh

The refresh on 29 Nov 2026 (`reports/refresh_2026-11-29.md`) added 183 fights
from 15 Aug to 21 Nov 2026, converted from Greco1899/scrape_ufc_stats by
`src/adapt_greco.py --base data/raw`. Greco lists 193 new fights in that period.
The 10 below were left out because a fighter couldn't be identified without
guessing (Greco's results name fighters but don't link their ids). They are
**not** in `data/raw` or `data/processed`: the model, the ratings and the app
treat them as if they never happened.

| Date | Event | Fight | ufcstats fight id | Reason |
|---|---|---|---|---|
| 2026-08-29 | UFC Fight Night: Nurmagomedov vs. Song | Lawrence Lui vs. Hector Santiago | ab5922e10699e869 | "Hector Santiago" not in Greco's fighter list |
| 2026-08-29 | UFC Fight Night: Nurmagomedov vs. Song | Ding Meng vs. Cam Nelson | 6cd4457edf4089f9 | "Cam Nelson" not in Greco's fighter list |
| 2026-09-12 | Noche UFC: Silva vs. Delgado | Jean Silva vs. Jose Delgado | 034c04e480d87b8f | "Jean Silva" is shared by two fighter ids |
| 2026-09-12 | Noche UFC: Silva vs. Delgado | Sean King III vs. Jessie Rosas | 5a91827fe8c1dc26 | "Sean King III" not in Greco's fighter list |
| 2026-09-26 | UFC Fight Night: Rosas Jr. vs. Barcelos | Mahammadali Osmanli vs. Ilimbek Akylbek | 3a70ed81e5611d24 | neither name is in Greco's fighter list |
| 2026-09-26 | UFC Fight Night: Rosas Jr. vs. Barcelos | Melissa Amaya vs. Tina Black | 7bff1b7a45666e98 | "Tina Black" not in Greco's fighter list |
| 2026-10-03 | UFC 332: Silva vs. Wang | Marcus McGhee vs. Anthony Romero | 041f9b7dd3542fa6 | "Anthony Romero" is shared by two fighter ids |
| 2026-10-17 | UFC Fight Night: Buckley vs. Malott | Julien Leblanc vs. Nick Galanti | b6ab5f1be3d3eb9e | "Nick Galanti" not in Greco's fighter list |
| 2026-10-31 | UFC Fight Night: Moicano vs. Nolan | Nick Klein vs. Joe Kropschot | f9bda28454d49c78 | "Joe Kropschot" not in Greco's fighter list |
| 2026-11-21 | UFC Fight Night: Prochazka vs. Stirling | Shoaib Yousaf vs. John Mitchell | 3ea07d2afb794f82 | "John Mitchell" not in Greco's fighter list |

Source: `skipped_fights` in the adapter's `adapt_summary.json` (output folder
`<project folder>\..\greco-adapted-2`, outside the project).

## What happens when a later Kaggle update contains them

`src/refresh_data.py` stops if a download adds fights dated on or before the
current last date ("new fights at known events": `late_fights` in `new_data`).
The data now ends on 21 Nov 2026, so a later Kaggle download that includes any of
these 10 fights **would be stopped** by that rule. Adding them would need that
rule relaxed for exactly these 10 fight ids (listed above) and nothing else.
Their fighters' Glicko ratings and running stats would then change from these
dates onwards, so the model should be retrained after such a change.

## A related check that would also stop a later Kaggle update

The known-rows check (`compare_known`) treats the 183 Greco-sourced fights as
known rows. A later Kaggle download would differ from them in at least two ways
that the check counts as substantive:

- **Bonuses:** Greco has none, so those 183 fights have no bonus rows. Kaggle's
  bonuses for them (Performance / Fight of the Night) would show up as changes.
- **Details text:** Greco joins lines without spaces (for example "InjuryNeck
  Injury"). On the fights both sources had, 398 of 8,769 (4.5%) differed this
  way.

Fighter details that were blank (height, reach, stance of the 16 new fighters)
and are filled in by Kaggle are allowed. So the next Kaggle refresh will also
need a decision on these rows, for example accepting Kaggle's bonuses and
details text for the 183 Greco-sourced fight ids only. Nothing was changed in
`refresh_data.py` for this.
