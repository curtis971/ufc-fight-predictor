"""Step 4: build leakage-safe "going into the fight" features.

Input:  data/processed/fights.csv, fighters.csv   (from clean.py)
Output: data/processed/features.csv  one row per fight, with each fighter's
        pre-fight stats (r_*, b_*) and the red-minus-blue differences (diff_*).

THE RULE: a fight's features may only use fights on EARLIER DATES.

How (the "shift by one" idea):
  1. Turn each fight into two rows, one per fighter ("long" table).
  2. Add up each fighter's numbers per fight DATE (early UFC tournaments had
     several fights for one fighter in one night).
  3. Running totals per fighter, in date order = totals AFTER each date.
  4. Shift those running totals down one date = totals GOING INTO each date.
  5. Turn totals into rates (strikes per minute, accuracy, ...).

Run from the project folder:  python src/features.py
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

FINISH_METHODS = {"KO/TKO", "Submission", "TKO - Doctor's Stoppage"}

# Order matters: check "Light Heavyweight" before "Heavyweight".
DIVISIONS = [
    "Strawweight", "Flyweight", "Bantamweight", "Featherweight", "Lightweight",
    "Welterweight", "Middleweight", "Light Heavyweight", "Heavyweight",
]

# Per-fighter totals we keep running sums of. "opp_" = what the opponent did
# to this fighter (used for defense and strikes absorbed).
COUNT_COLS = [
    "fights", "wins", "losses", "finish_wins", "stat_seconds",
    "sig_landed", "sig_atmp", "opp_sig_landed", "opp_sig_atmp",
    "td_success", "td_atmp", "opp_td_success", "opp_td_atmp",
    "kd", "sub_att",
]

# The features each fighter gets. diff_<name> = red minus blue.
FEATURES = [
    "n_fights", "win_rate", "streak", "days_since_last", "finish_rate",
    "age", "height", "reach",
    "slpm", "sapm", "str_acc", "str_def", "kd_per15",
    "td_per15", "td_acc", "td_def", "sub_per15", "glicko",
]

# Old rating (model-elo-v1, no longer a model input; kept so the harness can
# rerun it as the candidate elo_k64). Everyone starts at 1500; K = how many
# points one fight can move. K was chosen using training-period fights only
# (2001 to Aug 2024): K=64 gave the lowest log loss of 8/16/24/32/48/64/96.
ELO_START = 1500.0
ELO_K = 64.0

# Glicko rating (Glicko-1, Glickman 1999): the model's rating input since
# Nov 2026 (it was the pre-declared candidate elo_glicko_only). Constants fixed
# by hand before testing, nothing tuned: start 1500 / RD 350, one rating period
# per fight night, and RD grows with time out,
# RD = min(sqrt(RD^2 + c^2 * years), 350) with c = sqrt((350^2 - 50^2) / 5),
# i.e. a fighter at RD 50 is back to 350 after 5 years out.
GLICKO_START = ELO_START
RD_START = 350.0
RD_FLOOR_REF = 50.0     # only used to state c: 50 -> 350 in RD_RESET_YEARS
RD_RESET_YEARS = 5.0
GLICKO_C = math.sqrt((RD_START ** 2 - RD_FLOOR_REF ** 2) / RD_RESET_YEARS)
Q = math.log(10) / 400

# Plain-English names for charts and the app (diff_<key>).
FEATURE_LABELS = {
    "n_fights": "Prior UFC fights", "win_rate": "Win rate", "streak": "Win/loss streak",
    "days_since_last": "Days since last fight", "finish_rate": "Finish rate",
    "age": "Age", "height": "Height (in)", "reach": "Reach (in)",
    "slpm": "Sig. strikes landed / min", "sapm": "Sig. strikes absorbed / min",
    "str_acc": "Striking accuracy", "str_def": "Striking defense",
    "kd_per15": "Knockdowns / 15 min", "td_per15": "Takedowns / 15 min",
    "td_acc": "Takedown accuracy", "td_def": "Takedown defense",
    "sub_per15": "Sub attempts / 15 min", "stance_edge": "Southpaw vs orthodox",
    "glicko": "Glicko rating",
}


def normalize_weight_class(name: str) -> str:
    """'Ultimate Fighter 19 Middleweight Tournament' -> 'Middleweight';
    "Women's Strawweight" -> "Women's Strawweight"; 'Open Weight' -> 'Other'."""
    if "Super Heavyweight" in name:
        return "Other"
    for div in DIVISIONS:  # list order checks "Light Heavyweight" before "Heavyweight"
        if div in name:
            return f"Women's {div}" if "Women's" in name else div
    return "Other"


def to_long(fights: pd.DataFrame) -> pd.DataFrame:
    """One row per fighter per fight, with that fight's numbers for that fighter."""
    sides = []
    for me, op in (("r", "b"), ("b", "r")):
        has = fights["has_stats"].astype(bool)

        def stat(col: str) -> pd.Series:  # this fight's stat, 0 if stats unknown
            return fights[col].where(has, 0)

        won = fights["winner_id"] == fights[f"{me}_id"]
        sides.append(pd.DataFrame({
            "fight_id": fights["fight_id"],
            "date": fights["date"],
            "fighter_id": fights[f"{me}_id"],
            "fights": 1,
            "wins": won.astype(int),
            "losses": (fights["winner_id"] == fights[f"{op}_id"]).astype(int),
            "finish_wins": (won & fights["method"].isin(FINISH_METHODS)).astype(int),
            # Only count minutes from fights where we also have the stats,
            # so "per minute" rates divide like with like.
            "stat_seconds": fights["seconds_fought"].where(has, 0),
            "sig_landed": stat(f"{me}_sig_landed"),
            "sig_atmp": stat(f"{me}_sig_atmp"),
            "opp_sig_landed": stat(f"{op}_sig_landed"),
            "opp_sig_atmp": stat(f"{op}_sig_atmp"),
            "td_success": stat(f"{me}_td_success"),
            "td_atmp": stat(f"{me}_td_atmp"),
            "opp_td_success": stat(f"{op}_td_success"),
            "opp_td_atmp": stat(f"{op}_td_atmp"),
            "kd": stat(f"{me}_kd"),
            "sub_att": stat(f"{me}_sub_att"),
        }))
    return pd.concat(sides, ignore_index=True)


def streak_after_each_day(daily: pd.DataFrame) -> pd.Series:
    """Win/loss streak AFTER each date: +3 = three straight wins, -2 = two losses.
    Draws and no contests leave the streak unchanged. On a multi-fight night
    (tournament) wins are applied before the loss, which is how tournaments go."""
    out = np.zeros(len(daily))
    s, prev = 0, None
    for i, (fid, w, l) in enumerate(zip(daily.index.get_level_values(0), daily["wins"], daily["losses"])):
        if fid != prev:
            s, prev = 0, fid
        for _ in range(w):
            s = s + 1 if s >= 0 else 1
        for _ in range(l):
            s = s - 1 if s <= 0 else -1
        out[i] = s
    return pd.Series(out, index=daily.index)


def elo_ratings(fights: pd.DataFrame, k: float = ELO_K) -> tuple[pd.Series, dict]:
    """Elo ratings, updated only AFTER each fight date.

    Returns:
      pre   - rating going INTO each (fighter_id, date): uses earlier dates only
      final - each fighter's rating after every fight in `fights`
    All fights on one date use the ratings from before that date, and that
    night's changes are applied together afterwards (same rule as the other
    features, so same-night tournament bouts can't see each other).
    Win = 1, loss = 0, draw = 0.5; no contests don't change ratings.
    """
    rating: dict = {}
    pre: dict = {}
    for date, day in fights.sort_values("date").groupby("date", sort=True):
        for f in pd.unique(day[["r_id", "b_id"]].to_numpy().ravel()):
            pre[(f, date)] = rating.get(f, ELO_START)
        change: dict = {}
        for r, b, winner, status in zip(day["r_id"], day["b_id"], day["winner_id"], day["result_status"]):
            if status == "no_contest":
                continue
            expected_r = 1 / (1 + 10 ** ((pre[(b, date)] - pre[(r, date)]) / 400))
            actual_r = 1.0 if winner == r else 0.0 if winner == b else 0.5
            move = k * (actual_r - expected_r)
            change[r] = change.get(r, 0.0) + move
            change[b] = change.get(b, 0.0) - move
        for f, c in change.items():
            rating[f] = rating.get(f, ELO_START) + c
    index = pd.MultiIndex.from_tuples(pre.keys(), names=["fighter_id", "date"])
    return pd.Series(list(pre.values()), index=index, dtype=float), rating


def inflate_rd(rd: float, days: float) -> float:
    return min(math.sqrt(rd ** 2 + GLICKO_C ** 2 * days / 365.25), RD_START)


def _g(rd: float) -> float:
    return 1 / math.sqrt(1 + 3 * Q ** 2 * rd ** 2 / math.pi ** 2)


def glicko_update(r: float, rd: float, games: list[tuple[float, float, float]]) -> tuple[float, float]:
    """One Glicko-1 rating period. games = [(opp_r, opp_rd, score)], score 1/0.5/0."""
    if not games:
        return r, rd
    d_inv = 0.0
    total = 0.0
    for r_j, rd_j, s in games:
        g = _g(rd_j)
        e = 1 / (1 + 10 ** (-g * (r - r_j) / 400))
        d_inv += g ** 2 * e * (1 - e)
        total += g * (s - e)
    d_inv *= Q ** 2
    denom = 1 / rd ** 2 + d_inv
    return r + Q / denom * total, math.sqrt(1 / denom)


def glicko_ratings(fights: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Glicko-1 ratings, updated only AFTER each fight date (same rule as elo_ratings).

    Returns:
      pre   - DataFrame indexed by (fighter_id, date) with the values going INTO
              that date: glicko (rating), glicko_rd (deviation, after growing for
              time out) and glicko_debut (1 if no earlier fight). Earlier dates only.
      final - each fighter's rating after every fight in `fights` (every fighter
              who appears is included, 1500 if nothing ever moved them). This is
              the rating going into their next fight: time out grows the RD but
              never changes the rating itself.
    All of a night's bouts use pre-night values and are applied together as one
    rating period afterwards. No contests don't change ratings.
    """
    rating: dict = {}
    rd: dict = {}
    last: dict = {}
    rows: dict = {}
    for date, day in fights.sort_values("date", kind="mergesort").groupby("date", sort=True):
        ids = pd.unique(day[["r_id", "b_id"]].to_numpy().ravel())
        pre_r, pre_rd = {}, {}
        for f in ids:
            s = rd.get(f, RD_START)
            if f in last:
                s = inflate_rd(s, (date - last[f]).days)
            pre_r[f], pre_rd[f] = rating.get(f, GLICKO_START), s
            rows[(f, date)] = (pre_r[f], s, int(f not in last))
        games: dict = {}
        for r_id, b_id, winner, status in zip(day["r_id"], day["b_id"], day["winner_id"], day["result_status"]):
            if status == "no_contest":
                continue
            a = 1.0 if winner == r_id else 0.0 if winner == b_id else 0.5
            games.setdefault(r_id, []).append((pre_r[b_id], pre_rd[b_id], a))
            games.setdefault(b_id, []).append((pre_r[r_id], pre_rd[r_id], 1 - a))
        for f in ids:
            rating[f], rd[f] = glicko_update(pre_r[f], pre_rd[f], games.get(f, []))
            last[f] = date
    index = pd.MultiIndex.from_tuples(rows.keys(), names=["fighter_id", "date"])
    pre = pd.DataFrame(list(rows.values()), index=index, columns=["glicko", "glicko_rd", "glicko_debut"])
    return pre.astype({"glicko": float, "glicko_rd": float, "glicko_debut": int}), rating


def rates(t: pd.DataFrame) -> pd.DataFrame:
    """Turn running totals into readable rates. Blank (NaN) when there is
    nothing to divide by, e.g. a debut fighter, never a misleading 0."""
    def div(a, b):
        return t[a] / t[b].where(t[b] > 0)

    minutes = t["stat_seconds"].where(t["stat_seconds"] > 0) / 60
    decided = (t["wins"] + t["losses"]).where(lambda x: x > 0)
    return pd.DataFrame({
        "n_fights": t["fights"],
        "win_rate": t["wins"] / decided,
        "streak": t["streak"],
        "finish_rate": div("finish_wins", "fights"),
        "slpm": t["sig_landed"] / minutes,
        "sapm": t["opp_sig_landed"] / minutes,
        "str_acc": div("sig_landed", "sig_atmp"),
        "str_def": 1 - div("opp_sig_landed", "opp_sig_atmp"),
        "kd_per15": t["kd"] / (minutes / 15),
        "td_per15": t["td_success"] / (minutes / 15),
        "td_acc": div("td_success", "td_atmp"),
        "td_def": 1 - div("opp_td_success", "opp_td_atmp"),
        "sub_per15": t["sub_att"] / (minutes / 15),
    }, index=t.index)


def daily_totals(fights: pd.DataFrame) -> pd.DataFrame:
    """Per fighter per date: that day's numbers, sorted by fighter then date."""
    daily = to_long(fights).groupby(["fighter_id", "date"])[COUNT_COLS].sum().sort_index()
    daily["streak_after"] = streak_after_each_day(daily)
    return daily


def pre_fight_stats(fights: pd.DataFrame) -> pd.DataFrame:
    """Each fighter's stats GOING INTO each fight date (index: fighter_id, date)."""
    daily = daily_totals(fights)
    by_fighter = daily.groupby(level="fighter_id")

    # Running totals AFTER each date, then shift down one date = BEFORE it.
    before = by_fighter[COUNT_COLS].cumsum().groupby(level="fighter_id").shift(1).fillna(0)
    before["streak"] = by_fighter["streak_after"].shift(1).fillna(0)

    out = rates(before)
    dates = daily.index.get_level_values("date").to_series(index=daily.index)
    last_date = dates.groupby(level="fighter_id").shift(1)
    out["days_since_last"] = (dates - last_date).dt.days
    out["glicko"] = glicko_ratings(fights)[0]["glicko"].reindex(out.index)
    return out


def add_static(df: pd.DataFrame, fighters: pd.DataFrame, side: str, on_date: pd.Series) -> pd.DataFrame:
    """Height, reach, stance, and age ON the given date (never 'current' age)."""
    f = fighters.set_index("fighter_id")
    ids = df[f"{side}_id"]
    df[f"{side}_name"] = ids.map(f["name"])
    df[f"{side}_height"] = ids.map(f["height_in"])
    df[f"{side}_reach"] = ids.map(f["reach_in"])
    df[f"{side}_stance"] = ids.map(f["stance"])
    df[f"{side}_age"] = (on_date - ids.map(f["dob"])).dt.days / 365.25
    return df


def stance_edge(a: pd.Series, b: pd.Series) -> pd.Series:
    """+1 if A is southpaw vs an orthodox B, -1 the reverse, else 0."""
    return ((a == "Southpaw") & (b == "Orthodox")).astype(int) - ((a == "Orthodox") & (b == "Southpaw")).astype(int)


def build_features(fights: pd.DataFrame, fighters: pd.DataFrame, groups=()) -> pd.DataFrame:
    """One row per fight: r_* and b_* pre-fight stats plus diff_* = r - b.
    `groups`: optional candidate feature groups (see FEATURE_GROUPS). The default
    (none) is exactly what features.csv and train.py use."""
    pre = pre_fight_stats(fights)
    base = fights[["fight_id", "date", "event_name", "weight_class", "title_fight",
                   "r_id", "b_id", "r_win", "result_status"]].copy()
    base["weight_class"] = base["weight_class"].map(normalize_weight_class)

    for side in ("r", "b"):
        side_pre = pre.add_prefix(f"{side}_")
        base = base.merge(side_pre, left_on=[f"{side}_id", "date"], right_index=True,
                          how="left", validate="many_to_one")
        base = add_static(base, fighters, side, base["date"])

    for feat in FEATURES:
        base[f"diff_{feat}"] = base[f"r_{feat}"] - base[f"b_{feat}"]
    base["diff_stance_edge"] = stance_edge(base["r_stance"], base["b_stance"])
    if groups:
        base = base.merge(group_features(fights, fighters, groups), on="fight_id",
                          how="left", validate="one_to_one")
    return base


# ------------------------------------------------------------ opt-in feature groups
# Candidate features, NOT used by train.py or written to features.csv. They are
# built on request (build_features(..., groups=[...]) or group_features) so the
# evaluation harness can test them. Same rule as everything else: a fight only
# sees fights on EARLIER dates. Every model input is a red-minus-blue difference,
# and every constant below is fixed by hand (nothing is fitted).
LONG_LAYOFF_DAYS = 365
AGE_CENTRE = 30.0
FORM_WINDOW = 3     # last 3 fights
FORM_PRIOR = 2.0    # smoothed toward 0.5 as if 2 extra fights at 50%

FEATURE_GROUPS: dict[str, list[str]] = {
    # A. Layoff: log1p(days since last fight), layoff > 365 days, debut flag.
    "layoff": ["log_layoff", "long_layoff", "layoff_missing"],
    # B. Age curve: the age difference is the baseline's diff_age; this adds
    #    (age - 30)^2 and an "age unknown" flag.
    "age_curve": ["age_sq_c", "age_missing"],
    # C. Recent form: smoothed win rate over the last 3 fights.
    "form": ["form3"],
    # Round 2 (see round2_features). Rates are shrunk toward the all-fighter
    # average of EARLIER fight nights with ROUND2_PRIOR_FIGHTS fights' worth of weight.
    # D. Damage taken: strikes absorbed / min, knockdowns suffered / fight,
    #    previous KO/TKO losses, days since the last KO/TKO loss (capped).
    "damage": ["dmg_sapm", "kd_suffered_pf", "ko_losses", "days_since_ko_loss"],
    # E. Grappling style: takedown attempts / 15 min, control-time share,
    #    sub attempts / 15 min, share of landed sig. strikes thrown at distance.
    "grappling_style": ["td_att15", "ctrl_share", "sub_att15", "distance_share"],
    # F. Matchup: my takedown attempts x opponent's takedowns conceded (per 15 min),
    #    my strikes landed x opponent's strikes absorbed (per min); red's minus blue's.
    "matchup": ["td_matchup", "strike_matchup"],
}
ROUND2_GROUPS = ("damage", "grappling_style", "matchup")
ROUND2_PRIOR_FIGHTS = 5.0   # shrinkage weight: 5 average fights at the all-fighter rate
KO_DAYS_CAP = 1500          # days since last KO/TKO loss; no earlier KO/TKO loss = the cap
KO_METHODS = {"KO/TKO", "TKO - Doctor's Stoppage"}
# Every smoothed rate: (numerator total, denominator total, scale).
ROUND2_RATES = {
    "dmg_sapm": ("opp_sig_landed", "stat_seconds", 60),        # per minute
    "kd_suffered_pf": ("opp_kd", "stat_fights", 1),            # per fight with stats
    "td_att15": ("td_atmp", "stat_seconds", 900),              # per 15 minutes
    "ctrl_share": ("ctrl_seconds", "stat_seconds", 1),
    "sub_att15": ("sub_att", "stat_seconds", 900),
    "distance_share": ("dist_landed", "sig_landed", 1),
    "slpm_s": ("sig_landed", "stat_seconds", 60),              # matchup inputs only
    "td_conceded15": ("opp_td_success", "stat_seconds", 900),
}

FEATURE_LABELS.update({
    "log_layoff": "Layoff, log(1 + days)", "long_layoff": "Layoff over a year",
    "layoff_missing": "Debut (no layoff)", "age_sq_c": "Age curve ((age - 30)²)",
    "age_missing": "Age unknown", "form3": "Recent form (last 3)",
    "dmg_sapm": "Strikes absorbed / min (smoothed)", "kd_suffered_pf": "Knockdowns suffered / fight",
    "ko_losses": "Previous KO/TKO losses", "days_since_ko_loss": "Days since last KO/TKO loss",
    "td_att15": "Takedown attempts / 15 min", "ctrl_share": "Control-time share",
    "sub_att15": "Sub attempts / 15 min (smoothed)", "distance_share": "Distance share of strikes",
    "td_matchup": "Takedowns x opponent's TDs conceded", "strike_matchup": "Strikes x opponent's absorbed",
})


def group_columns(groups) -> list[str]:
    """Model columns (diff_*) for the given group names, in a fixed order."""
    unknown = set(groups) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"unknown feature group(s) {sorted(unknown)}; choose from {list(FEATURE_GROUPS)}")
    return [f"diff_{c}" for g in FEATURE_GROUPS if g in groups for c in FEATURE_GROUPS[g]]


def recent_form(fights: pd.DataFrame, window: int = FORM_WINDOW, prior: float = FORM_PRIOR) -> pd.Series:
    """Smoothed win rate over each fighter's last `window` fights going INTO each
    date (index: fighter_id, date). Win = 1, draw = 0.5, loss = 0; no contests are
    skipped. (score + prior * 0.5) / (n + prior). NaN when there is no earlier
    result (a debut). Fights on the same night never see each other: the value
    for a date only uses fights on earlier dates. On a tournament night, wins
    count before the loss (as in the streak), which only matters for which fights
    fall inside the window on a LATER date."""
    rows = []
    for me, op in (("r", "b"), ("b", "r")):
        rows.append(pd.DataFrame({
            "fighter_id": fights[f"{me}_id"], "date": fights["date"],
            "status": fights["result_status"],
            "score": np.where(fights["winner_id"] == fights[f"{me}_id"], 1.0,
                              np.where(fights["winner_id"] == fights[f"{op}_id"], 0.0, 0.5)),
        }))
    long = pd.concat(rows, ignore_index=True)
    dates = long[["fighter_id", "date"]].drop_duplicates()
    counted = long[long["status"] != "no_contest"].sort_values(
        ["fighter_id", "date", "score"], ascending=[True, True, False], kind="mergesort")

    out = {}
    by_fighter = dict(tuple(counted.groupby("fighter_id")))
    for fid, d in dates.groupby("fighter_id")["date"]:
        h = by_fighter.get(fid)
        h_dates = h["date"].to_numpy() if h is not None else np.array([], dtype="datetime64[ns]")
        h_score = h["score"].to_numpy() if h is not None else np.array([])
        for date in d:
            n_before = int(np.searchsorted(h_dates, np.datetime64(date), side="left"))
            last = h_score[max(0, n_before - window):n_before]
            out[(fid, date)] = (last.sum() + prior * 0.5) / (len(last) + prior) if len(last) else np.nan
    index = pd.MultiIndex.from_tuples(out.keys(), names=["fighter_id", "date"])
    return pd.Series(list(out.values()), index=index, dtype=float)


def round2_long(fights: pd.DataFrame) -> pd.DataFrame:
    """One row per fighter per fight with the round-2 counts (stats 0 when unknown)."""
    has = fights["has_stats"].astype(bool)
    sides = []
    for me, op in (("r", "b"), ("b", "r")):
        def stat(col):
            return fights[col].where(has, 0).fillna(0)

        lost = fights["winner_id"] == fights[f"{op}_id"]
        sides.append(pd.DataFrame({
            "fighter_id": fights[f"{me}_id"], "date": fights["date"],
            "fights": 1, "stat_fights": has.astype(int),
            "stat_seconds": fights["seconds_fought"].where(has, 0).fillna(0),
            "opp_sig_landed": stat(f"{op}_sig_landed"), "opp_kd": stat(f"{op}_kd"),
            "td_atmp": stat(f"{me}_td_atmp"), "ctrl_seconds": stat(f"{me}_ctrl_seconds"),
            "sub_att": stat(f"{me}_sub_att"), "dist_landed": stat(f"{me}_sig_str_landed_distance"),
            "sig_landed": stat(f"{me}_sig_landed"), "opp_td_success": stat(f"{op}_td_success"),
            "ko_loss": (lost & fights["method"].isin(KO_METHODS)).astype(int),
        }))
    return pd.concat(sides, ignore_index=True)


def round2_features(fights: pd.DataFrame, prior: float = ROUND2_PRIOR_FIGHTS) -> pd.DataFrame:
    """Per (fighter_id, date): the round-2 values going INTO that date.

    Smoothed rate = (num + prior * G_num / G_n) / (den + prior * G_den / G_n), where
    num / den are the fighter's own totals from earlier dates and G_* are the totals
    of ALL fighters from earlier dates (G_n = fighter-fights). That is `prior`
    average fights at the all-fighter rate; the all-fighter rate never includes the
    current night or later. Blank only when there is no earlier night at all.
    A debut fighter therefore gets the all-fighter rate.
    """
    long = round2_long(fights)
    count_cols = [c for c in long.columns if c not in ("fighter_id", "date")]
    daily = long.groupby(["fighter_id", "date"])[count_cols].sum().sort_index()
    before = daily.groupby(level="fighter_id")[count_cols].cumsum().groupby(level="fighter_id").shift(1).fillna(0)

    glob = long.groupby("date")[count_cols].sum().sort_index().cumsum().shift(1)  # earlier nights only
    dates = daily.index.get_level_values("date")
    g = glob.reindex(dates).set_axis(daily.index)
    n = g["fights"].where(g["fights"] > 0)

    out = pd.DataFrame(index=daily.index)
    for name, (num, den, scale) in ROUND2_RATES.items():
        total_den = before[den] + prior * g[den] / n
        out[name] = scale * (before[num] + prior * g[num] / n) / total_den.where(total_den > 0)

    out["ko_losses"] = before["ko_loss"].astype(float)
    # Date of the latest KO/TKO loss on an EARLIER date.
    ko_date = pd.Series(dates.where(daily["ko_loss"].to_numpy() > 0), index=daily.index)
    last_ko = ko_date.groupby(level="fighter_id").ffill().groupby(level="fighter_id").shift(1)
    days = (pd.Series(dates, index=daily.index) - last_ko).dt.days
    out["days_since_ko_loss"] = days.fillna(KO_DAYS_CAP).clip(upper=KO_DAYS_CAP).astype(float)
    return out


def _neutral_diff(df: pd.DataFrame, col: str, either_missing: pd.Series) -> None:
    """diff_<col> = red - blue, set to 0 when either fighter's value is unknown."""
    df[f"diff_{col}"] = (df[f"r_{col}"] - df[f"b_{col}"]).where(~either_missing, 0.0)


def group_features(fights: pd.DataFrame, fighters: pd.DataFrame, groups) -> pd.DataFrame:
    """One row per fight (fight_id plus r_*, b_*, diff_* for the requested groups)."""
    group_columns(groups)  # validates the names
    out = fights[["fight_id", "date", "r_id", "b_id"]].copy()
    need_days = "layoff" in groups
    if need_days:
        # Days since the fighter's previous fight DATE (earlier dates only).
        d = to_long(fights)[["fighter_id", "date"]].drop_duplicates().sort_values(["fighter_id", "date"])
        d["days"] = (d["date"] - d.groupby("fighter_id")["date"].shift(1)).dt.days
        days = d.set_index(["fighter_id", "date"])["days"]
    if "form" in groups:
        form = recent_form(fights)
    r2 = round2_features(fights) if set(groups) & set(ROUND2_GROUPS) else None
    dob = fighters.set_index("fighter_id")["dob"]

    for s in ("r", "b"):
        key = pd.MultiIndex.from_arrays([out[f"{s}_id"], out["date"]])
        if need_days:
            dd = pd.Series(days.reindex(key).to_numpy(), index=out.index)
            out[f"{s}_layoff_missing"] = dd.isna().astype(int)
            out[f"{s}_log_layoff"] = np.log1p(dd)
            out[f"{s}_long_layoff"] = (dd > LONG_LAYOFF_DAYS).astype(float).where(dd.notna())
        if "age_curve" in groups:
            age = (out["date"] - out[f"{s}_id"].map(dob)).dt.days / 365.25
            out[f"{s}_age_missing"] = age.isna().astype(int)
            out[f"{s}_age_sq_c"] = (age - AGE_CENTRE) ** 2
        if "form" in groups:
            out[f"{s}_form3"] = form.reindex(key).to_numpy()
        if r2 is not None:
            vals = r2.reindex(key)
            for grp in ("damage", "grappling_style"):
                if grp in groups:
                    for c in FEATURE_GROUPS[grp]:
                        out[f"{s}_{c}"] = vals[c].to_numpy()
            if "matchup" in groups:
                for c in ("slpm_s", "dmg_sapm", "td_att15", "td_conceded15"):
                    out[f"_{s}_{c}"] = vals[c].to_numpy()

    if need_days:
        either = (out["r_layoff_missing"] | out["b_layoff_missing"]).astype(bool)
        for c in ("log_layoff", "long_layoff"):
            _neutral_diff(out, c, either)
        out["diff_layoff_missing"] = out["r_layoff_missing"] - out["b_layoff_missing"]
    if "age_curve" in groups:
        _neutral_diff(out, "age_sq_c", (out["r_age_missing"] | out["b_age_missing"]).astype(bool))
        out["diff_age_missing"] = out["r_age_missing"] - out["b_age_missing"]
    if "form" in groups:
        _neutral_diff(out, "form3", out["r_form3"].isna() | out["b_form3"].isna())
    if "matchup" in groups:
        # Each fighter's attack x the opponent's matching weakness; diff = red's minus blue's.
        for me, op in (("r", "b"), ("b", "r")):
            out[f"{me}_td_matchup"] = out[f"_{me}_td_att15"] * out[f"_{op}_td_conceded15"]
            out[f"{me}_strike_matchup"] = out[f"_{me}_slpm_s"] * out[f"_{op}_dmg_sapm"]
        out = out.drop(columns=[c for c in out.columns if c.startswith("_")])
    for grp in ROUND2_GROUPS:
        if grp in groups:
            for c in FEATURE_GROUPS[grp]:
                _neutral_diff(out, c, out[f"r_{c}"].isna() | out[f"b_{c}"].isna())
    return out.drop(columns=["date", "r_id", "b_id"])


def current_stats(fights: pd.DataFrame, fighters: pd.DataFrame, as_of: pd.Timestamp,
                  glicko_final: dict | None = None) -> pd.DataFrame:
    """Each fighter's stats going into a HYPOTHETICAL fight on `as_of`
    (for the app): all their fights before that date, age on that date.
    `glicko_final` = glicko_ratings(fights before as_of)[1] if the caller already has it
    (the app computes it once per date); otherwise it is computed here."""
    fights = fights[fights["date"] < as_of]
    daily = daily_totals(fights)
    by_fighter = daily.groupby(level="fighter_id")
    totals = by_fighter[COUNT_COLS].sum()
    totals["streak"] = by_fighter["streak_after"].last()
    out = rates(totals)
    # Glicko rating after every fight BEFORE as_of = the batch pipeline's
    # pre-fight rating for a fight on as_of.
    final = glicko_ratings(fights)[1] if glicko_final is None else glicko_final
    out["glicko"] = pd.Series(final, dtype=float).reindex(out.index)
    last = daily.reset_index().groupby("fighter_id")["date"].max()
    out["days_since_last"] = (as_of - last).dt.days
    out = out.reset_index().rename(columns={"fighter_id": "x_id"})
    out = add_static(out, fighters, "x", pd.Series(as_of, index=out.index))
    return out.rename(columns=lambda c: c.removeprefix("x_")).rename(columns={"id": "fighter_id"})


def load_processed(processed: Path = PROCESSED) -> tuple[pd.DataFrame, pd.DataFrame]:
    fights = pd.read_csv(processed / "fights.csv", parse_dates=["date"])
    fighters = pd.read_csv(processed / "fighters.csv", parse_dates=["dob"])
    return fights, fighters


def main(processed: Path = PROCESSED) -> None:
    fights, fighters = load_processed(processed)
    feats = build_features(fights, fighters)
    feats.to_csv(processed / "features.csv", index=False)

    diff_cols = [c for c in feats.columns if c.startswith("diff_")]
    print(f"features.csv: {len(feats):,} fights x {len(diff_cols)} diff features")
    print("weight classes:", feats["weight_class"].value_counts().to_dict())
    print("\nShare of fights where each diff is blank (one or both fighters unknown):")
    print(feats[diff_cols].isna().mean().round(3).sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
