"""Fighter profiles and division leaderboards (used by app.py and the tests).

Context only - nothing here changes the model. Like every other number in the
app, only UFC fights strictly before the "Stats as of" date are used. Ratings come
from the same Glicko code the model uses (src/features.py: same constants, one
rating period per fight night), so a profile's latest rating is exactly the
rating the Predict tab feeds the model for that date.
"""

import pandas as pd

from src import head_to_head as h2h
from src.features import glicko_ratings

ACTIVE_DAYS = 540     # "active" = last UFC fight within this many days before the date
TOP_N = 15
RESULT = {"W": "Win", "L": "Loss", "D": "Draw", "NC": "No contest"}


def _before(fights: pd.DataFrame, as_of) -> pd.DataFrame:
    return fights[fights["date"] < pd.Timestamp(as_of)]


def ratings_before(fights: pd.DataFrame, as_of) -> tuple[pd.DataFrame, dict]:
    """glicko_ratings() on fights before `as_of` only: (pre-night table, final ratings)."""
    return glicko_ratings(_before(fights, as_of))


def rating_history(fights: pd.DataFrame, names: pd.Series, fighter_id: str, as_of,
                   ratings: tuple[pd.DataFrame, dict] | None = None) -> pd.DataFrame:
    """One row per UFC fight of `fighter_id` before `as_of`, oldest first:
    date, opponent, result, rating (their Glicko rating after that fight night).
    `ratings` = ratings_before(fights, as_of), passed in to avoid recomputing it.

    A night's bouts form one rating period, so on a tournament night every bout
    shows the same after-night rating. Time out never changes a rating, so the
    rating after a night is the rating going into the next one (and the last row
    is the rating going into a fight on `as_of`)."""
    pre, final = ratings if ratings is not None else ratings_before(fights, as_of)
    rows = h2h.fighter_results(fights, fighter_id, as_of)
    if rows.empty:
        return pd.DataFrame(columns=["date", "opponent", "result", "rating"])
    nights = pre.xs(fighter_id, level="fighter_id")["glicko"].sort_index()
    after = pd.Series(list(nights.iloc[1:]) + [final[fighter_id]], index=nights.index)
    return pd.DataFrame({
        "date": rows["date"],
        "opponent": rows["opponent_id"].map(lambda o: names.get(o, o)),
        "result": rows["result"].map(RESULT),
        "rating": rows["date"].map(after).astype(float),
    })


RD_BAND = 1.96              # rating ± 1.96 RD: Glicko's usual ~95% range
SCORE = {"W": 1.0, "L": 0.0, "D": 0.5}   # no contests don't change ratings


def rating_history_rd(fights: pd.DataFrame, names: pd.Series, fighter_id: str, as_of,
                      ratings: tuple[pd.DataFrame, dict] | None = None) -> pd.DataFrame:
    """rating_history() plus the rating deviation (RD) after each fight night and the
    band rating ± 1.96 RD (low, high).

    Read-only use of the existing ratings: the post-night RD isn't stored, so it is
    worked out by features.glicko_update from the stored pre-night values of the
    fighter and their opponents, the same inputs the engine used. `rating_check` is
    the post-night rating that gives, which must equal `rating` (the tests check it)."""
    from src.features import glicko_update
    ratings = ratings if ratings is not None else ratings_before(fights, as_of)
    pre = ratings[0]
    hist = rating_history(fights, names, fighter_id, as_of, ratings)
    if hist.empty:
        return hist.assign(rd=[], low=[], high=[], rating_check=[])
    rows = h2h.fighter_results(fights, fighter_id, as_of)
    post = {}
    for date, night in rows.groupby("date", sort=True):
        r0, rd0 = pre.loc[(fighter_id, date), ["glicko", "glicko_rd"]]
        games = [(pre.at[(o, date), "glicko"], pre.at[(o, date), "glicko_rd"], SCORE[res])
                 for o, res in zip(night["opponent_id"], night["result"]) if res in SCORE]
        post[date] = glicko_update(float(r0), float(rd0), games)
    rd = rows["date"].map(lambda d: post[d][1]).astype(float).to_numpy()
    return hist.assign(rd=rd, low=hist["rating"] - RD_BAND * rd, high=hist["rating"] + RD_BAND * rd,
                       rating_check=rows["date"].map(lambda d: post[d][0]).astype(float).to_numpy())


def records(fights: pd.DataFrame, as_of) -> pd.DataFrame:
    """UFC record per fighter before `as_of` (index fighter_id): wins, losses, draws,
    no_contests, last_fight and record ("W-L-D", plus ", N NC" when there are any)."""
    past = _before(fights, as_of)
    long = pd.concat([past[["date", "winner_id", "result_status"]].assign(fighter_id=past[s])
                      for s in ("r_id", "b_id")])
    won = long["winner_id"].eq(long["fighter_id"])
    g = long.assign(
        wins=won,
        losses=long["result_status"].eq("win") & ~won,
        draws=long["result_status"].eq("draw"),
        no_contests=long["result_status"].eq("no_contest"),
    ).groupby("fighter_id")
    out = g[["wins", "losses", "draws", "no_contests"]].sum().astype(int)
    out["last_fight"] = g["date"].max()
    out["record"] = format_record(out)
    return out


def format_record(r: pd.DataFrame) -> pd.Series:
    text = r["wins"].astype(str) + "-" + r["losses"].astype(str) + "-" + r["draws"].astype(str)
    return text.where(r["no_contests"] == 0, text + ", " + r["no_contests"].astype(str) + " NC")


def active_ranking(people: pd.DataFrame, division: str, as_of) -> pd.DataFrame:
    """Every active fighter in `division`, best Glicko rating first, with a Rank column.
    `people` needs fighter_id, name, division, glicko and last_fight (e.g. the app's
    roster). Ties are broken by name so the order is stable. May be empty."""
    cutoff = pd.Timestamp(as_of) - pd.Timedelta(days=ACTIVE_DAYS)
    active = people[(people["division"] == division) & (people["last_fight"] >= cutoff)
                    & people["glicko"].notna()]
    out = active.sort_values(["glicko", "name"], ascending=[False, True], kind="mergesort")
    out = out.reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def leaderboard(people: pd.DataFrame, recs: pd.DataFrame, division: str, as_of,
                top: int = TOP_N) -> pd.DataFrame:
    """Top `top` active fighters in `division`: Rank, Fighter, Rating, UFC record,
    Last fight. `recs` = records(fights, as_of). Empty (same columns) if nobody is active."""
    ranked = active_ranking(people, division, as_of).head(top)
    return pd.DataFrame({
        "Rank": ranked["rank"],
        "Fighter": ranked["name"],
        "Rating": ranked["glicko"].round().astype(int),
        "UFC record": ranked["fighter_id"].map(recs["record"]),
        "Last fight": ranked["last_fight"].dt.strftime("%d %b %Y"),
    }, columns=["Rank", "Fighter", "Rating", "UFC record", "Last fight"])


def division_rank(people: pd.DataFrame, fighter_id: str, as_of) -> tuple[int, int] | None:
    """(rank, number of active fighters) in the fighter's division, or None if inactive."""
    me = people[people["fighter_id"] == fighter_id]
    if me.empty:
        return None
    ranked = active_ranking(people, me["division"].iloc[0], as_of)
    hit = ranked.loc[ranked["fighter_id"] == fighter_id, "rank"]
    return (int(hit.iloc[0]), len(ranked)) if len(hit) else None


def last_fights(fights: pd.DataFrame, names: pd.Series, fighter_id: str, as_of, n: int = 5) -> pd.DataFrame:
    """Their last `n` UFC fights before `as_of`, newest first: Date, Opponent, Result, Method, Round."""
    rows = h2h.fighter_results(fights, fighter_id, as_of).iloc[::-1].head(n)
    return pd.DataFrame({
        "Date": rows["date"].dt.strftime("%d %b %Y"),
        "Opponent": rows["opponent_id"].map(lambda o: names.get(o, o)),
        "Result": rows["result"].map(RESULT),
        "Method": rows["method"].map(h2h.short_method),
        "Round": rows["round"].map(lambda v: "–" if pd.isna(v) else f"{v:.0f}"),
    }).reset_index(drop=True)
