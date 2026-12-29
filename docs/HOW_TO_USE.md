# How to use the UFC Fight Predictor

## What it is, and what it isn't

It is a program that looks at every UFC fight since 1993 and estimates each fighter's
chance of winning a new fight. Tested on about 2,500 recent fights it never saw, its
favourite won about 63 times in 100. A coin would manage 50.

It is **not** betting advice, and it is not a crystal ball. It only knows past results
and fight statistics.

## Starting it

**First time on a new computer?** If the app says some files are missing, the fight data
hasn't been built yet. The message lists the steps; "Data" in the README explains them.

1. Open the project folder (the one with **start_app.bat** in it) and double-click
   **start_app.bat**. (A desktop shortcut does the same.) A black window opens. Leave it
   open: it is the app's engine.
2. After a few seconds, the app opens in your web browser.
3. To stop the app, close the black window.

**Just practising?** Use **start_app_test_journal.bat** instead. An amber "Test journal
in use" bar at the top reminds you that nothing you save goes into the real journal.

## Predicting one fight

1. Open the **Predict a fight** tab.
2. Choose **Fighter A** and **Fighter B**. You can type part of a name to search.
3. If a name won't come up, open **Can't find a fighter?** and type it as best you
   can; spelling mistakes are fine. Then click **Use as Fighter A** (or B).

Each fighter gets a percentage: their chance of winning. Below it are the reasons
behind the pick, the fighters' stats side by side, and their past meetings.

## Predicting a whole card and saving it

1. Open the **Fight card** tab.
2. Paste the fights, one per line, written like "Fighter A vs Fighter B". To try it out,
   open **Example** and press **Use this example**: it fills in a recent event and sets
   "Stats as of" to the day before it, so you see what the app would have said beforehand.
3. Set the **Fight date**. You can also type the event name.
4. If a name isn't recognised, the app asks you to pick the right fighter. It never
   guesses. A fighter it knows but who has no UFC fight yet (a UFC debut) is named as such,
   and that fight gets no prediction.
5. Look at the table. Under it you'll find "what to expect" (how many picks should come
   good) and **Why the model picks who it picks**.
6. Press **Save all to journal**. The app lists exactly what it saved, and skips
   anything already saved.
7. **Download event report** gives you a one-page summary to print or send.

## "Before the UFC": newcomers' records

Some fighters on a card have had only one or two UFC fights, or none yet. For them the
Fight card tab adds a small **Before the UFC** box under the table. Click it to open it.
It shows:

- their professional record before they joined the UFC, e.g. 14-0;
- how often they won inside the distance (by knockout or submission);
- whether they fought on Dana White's Contender Series;
- the date of their last fight before the UFC, and their last five fights.

**It is for information only.** The percentages never use it, and opening it, or not
having it, never changes a prediction.

**"Not in our data" means no prediction.** The program only knows fighters who have had
at least one UFC fight in its data. A fighter making their UFC debut, or one who
debuted after the last data refresh, isn't in that list. So the app can't predict their
fight: it asks you to pick a name or skip the fight, as it always has. Their Before the
UFC box still appears, so you can see who they are.

A fighter with a long UFC record gets no box: their UFC fights already tell the story.

## Before a card: fetching newcomers' records

The boxes read records saved on this computer. The app itself never goes online for
them. To fetch records for a new card's newcomers, do this a day or two before the event:

1. Open a PowerShell window in the project folder, as in the monthly refresh
   below.
2. Type the command with each newcomer's name in quotes, then press Enter:

```
.\.venv\Scripts\python.exe src\fetch_card_records.py "First Fighter" "Second Fighter"
```

It's fine to list everyone on the card. It only fetches fighters with two or fewer UFC
fights whose record isn't saved yet, and says which ones it skipped and why. It ends by
saying how many requests it used and how many are left this month.

**Mind the allowance.** The free plan gives about **100 requests a month**: one per
fighter, plus one to check the allowance. The command won't start if fewer than 50 are
left, so a buffer is always kept. If it stops with a message about a limit, wait. Don't
run it again straight away.

**The saved records stay on this computer**, in `data\pro_history_raw`. The provider's
terms forbid sharing the raw data, so that folder is never uploaded or shared with the
project.

## Running a whole card in one command

If you'd rather not paste a card into the app, one command does the same job and
writes the results to files. It reads the card, checks every name, predicts every fight
it can and writes a report. It uses exactly the same model and the same steps as the
**Fight card** tab, so the percentages are the same. It doesn't think for itself: it
just does those steps in order, and leaves anything it isn't sure of for you.

1. Save the card as a text file, one fight per line, written like "Fighter A vs
   Fighter B", for example `card.txt` in the project folder.
2. Open a PowerShell window in the project folder, as in the monthly refresh below.
3. Type this (with your event's name and date), then press Enter:

```
.\.venv\Scripts\python.exe src\run_card.py --card card.txt --event "UFC 330" --fight-date 2026-12-20
```

It prints a short summary and where the files are. They go in the `reports\card_runs`
folder, named after the event and date:

- **a report** (the `.md` file; any text editor opens it): every prediction with its
  likely range, its tier (coin flip, lean or strong) and its flags, how many picks should
  come good, the fights the model is least sure about, and why it picks who it picks;
- **the event report** (the `.html` file): the same one-page summary as the app's
  **Download event report**;
- **a small log** (the `_log.json` file): what you asked for, the "Stats as of" date,
  the counts, every fight it skipped and why, and any requests it made online.

What it does with the hard cases:

- **A name it can't match exactly** (a typo, or two fighters with the same name) is
  never guessed. The fight is skipped and listed under **Needs a human**, with the same
  "Did you mean" suggestions the app gives. Fix the name in the file and run it again.
- **A UFC debut**, or a fighter with no UFC fight before the "Stats as of" date, gets
  **no prediction**, as in the app.
- **"Stats as of"** is the day before the fight date, so the event's own fights are never
  counted. Add `--as-of 2026-12-18` to choose another day.

Two things it only does if you ask:

- **Going online.** Normally it never goes online: the "Before the UFC" boxes come from
  records already saved on this computer. Add `--fetch-records` to fetch missing records
  first. That uses the same command as "Before a card" above, with the same allowance
  rules (it won't start if fewer than 50 requests are left this month).
- **Saving to the journal.** Normally nothing is saved. Add `--save-to-journal` and it
  lists exactly what it would save (each fight, the pick, its percentage and the fight
  date), says which are already saved and skips them, then asks you to type **YES**.
  Anything else, or just pressing Enter, saves nothing. Fights without a prediction are
  never saved. With the test journal in use (as with start_app_test_journal.bat), it
  says so.

## Two fighters with the same name

Sometimes two UFC fighters share a name (there are two called Bruno Silva). The app and
the one-command run never pick one for you. You can say which one you mean on the card
itself, by adding their weight class in square brackets after the name:

```
Bruno Silva [Flyweight] vs Jafel Filho
```

- The weight class is the one from the fighter's **latest UFC fight** in the data. Capitals
  and accents don't matter, and women's classes are written in full, like
  `[Women's Strawweight]`.
- If both fighters last fought in the same weight class, use the start of their id
  instead, like `[id:294aa73d]` (the first 8 characters).
- You don't have to work these out: when a name is shared, the app (under the pick box)
  and the report (under **Needs a human**) show the exact text to type for each fighter,
  with their record and the year they last fought, for example
  `Bruno Silva [Flyweight]` (5-6, 1 D/NC, last fought 2026).
- If the brackets don't settle it (the weight class matches neither fighter, or still
  matches both), or they disagree with the only fighter of that name (say
  `[Heavyweight]` after a flyweight), nothing is guessed: the fight waits for you, with
  the reason.
- A name only one fighter has works as before; brackets that agree with that fighter
  change nothing. The journal saves the plain names, without the brackets.
- A fighter with no UFC fight yet has no weight class, so only the id form could name
  them, and their fight still gets no prediction.

## Recording the results

After the fights, open the **Journal** tab.

- **Automatically:** once the data has been refreshed (see below), press **Check for
  results**. Tick each result that is right, then press **Write ticked results**.
  Nothing is written until you do.
- **By hand:** under **Record a result**, pick the fight, choose the winner and press
  **Save result**.

From 10 scored fights, a chart shows how your picks are doing over time.

## Coin flip, lean, strong

- **Coin flip (under 55%):** the stats hardly separate the fighters. In testing the
  favourite won about 54 times in 100, barely better than a coin.
- **Lean (55 to 65%):** a mild favourite. It won about 63 times in 100.
- **Strong (over 65%):** a clear favourite. It won about 74 times in 100, so it still
  lost about one fight in four.

## What "likely 66%–70%" means

The main percentage is the best estimate. The "likely" range shows how much that
estimate would move if the program had learned from a slightly different set of past
fights. A narrow range means the estimate is steady. A wide range usually means a
fighter has had few UFC fights.

It does **not** cover injuries or luck.

## The monthly refresh

About once a month, after new events have happened, load the latest fight results.

1. Open the project folder (the one with **start_app.bat** in it).
2. Click the address bar at the top of the window, type `powershell` and press Enter.
3. Paste this line and press Enter:

```
.\.venv\Scripts\python.exe src\refresh_greco.py --greco "$HOME\Documents\greco-data"
```

4. Read what it says, and type YES when it asks.
5. Close the app's black window and start the app again.
6. In the Journal, press **Check for results**.

The app's front page says how old its data is. After three weeks it shows an amber note.

## Things it can't know

- injuries, illness, or a bad training camp
- a difficult weight cut, or missing weight
- short-notice opponent changes
- a fighter moving up or down a weight class for the first time
- motivation, age catching up suddenly, or anything else that isn't in past results

When you know something like this, trust your own judgement over the percentage.
