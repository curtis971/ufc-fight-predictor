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
