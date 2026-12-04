"""Step 3: clean the raw Kaggle CSVs into two tidy tables.

Inputs  (data/raw, from Kaggle "UFC DATASETS 1994-2026" by neelagiriaditya, CC0):
    event.csv, fight.csv, round.csv, fighter.csv
Outputs (data/processed):
    fights.csv    one row per UFC fight: who, when, outcome, seconds fought,
                  and each corner's stat totals FOR THAT FIGHT (r_* / b_*)
    fighters.csv  one row per fighter: height, reach, stance, date of birth

Deliberately NOT used:
    master.csv          its career stats (slpm, td_def, ...) are snapshots taken
                        on the scrape date, so they include future fights.
    fighter.csv career  same snapshot problem (slpm ... sub_avg).
    fighter.csv weight  the fighter's current division, not the one at fight time.

This script only tidies data. It computes no "before the fight" features;
that is features.py's job, so nothing here can leak future information.

Run from the project folder:  python src/clean.py
"""

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

# Official UFC events. Excludes other promotions hosted on UFCStats (PRIDE,
# Strikeforce, ...) and UFC-run shows that don't count on a fighter's UFC
# record (Dana White's Contender Series "DWCS", "Road to UFC").
UFC_EVENT_PATTERN = re.compile(r"^(?:UFC\b|The Ultimate Fighter\b|Noche UFC\b)")

# Per-round stats we add up into per-fight totals (same names, r_ and b_ sides).
ROUND_STATS = [
    "kd", "sig_landed", "sig_atmp", "total_str_landed", "total_str_atmp",
    "td_success", "td_atmp", "sub_att", "rev",
    "sig_str_landed_head", "sig_str_atmp_head",
    "sig_str_landed_body", "sig_str_atmp_body",
    "sig_str_landed_leg", "sig_str_atmp_leg",
    "sig_str_landed_distance", "sig_str_atmp_distance",
    "sig_str_landed_clinch", "sig_str_atmp_clinch",
    "sig_str_landed_ground", "sig_str_atmp_ground",
]


def clock_to_seconds(s: pd.Series) -> pd.Series:
    """'4:32' -> 272.0; missing or malformed -> NaN."""
    parts = s.str.strip().str.extract(r"^(\d+):(\d{1,2})$").astype(float)
    return parts[0] * 60 + parts[1]


def height_to_inches(s: pd.Series) -> pd.Series:
    """5' 10" -> 70.0; missing -> NaN."""
    parts = s.str.extract(r"(\d+)'\s*(\d+)").astype(float)
    return parts[0] * 12 + parts[1]


def seconds_fought(time_format: str, finish_round: int, finish_secs: float) -> float:
    """Total fight duration in seconds.

    time_format looks like '3 Rnd (5-5-5)' = three 5-minute rounds. A fight that
    ended at 1:11 of round 2 lasted 5 min (round 1) + 71 s.
    Formats with no round lengths (e.g. 'No Time Limit') are only usable when the
    fight ended in round 1.
    """
    if pd.isna(finish_secs):
        return float("nan")
    m = re.search(r"\(([\d\-]+)\)", time_format or "")
    if not m:
        return finish_secs if finish_round == 1 else float("nan")
    lengths = [int(x) for x in m.group(1).split("-")]
    if finish_round - 1 > len(lengths):
        return float("nan")
    return sum(lengths[: finish_round - 1]) * 60 + finish_secs


def load_events(raw: Path = RAW) -> pd.DataFrame:
    ev = pd.read_csv(raw / "event.csv")
    ev["event_name"] = ev["event_name"].str.strip()
    ev["date"] = pd.to_datetime(ev["date"], format="%Y-%m-%d")
    ev["is_ufc"] = ev["event_name"].str.contains(UFC_EVENT_PATTERN)
    return ev[["event_id", "event_name", "date", "is_ufc"]]


def fight_totals(rounds: pd.DataFrame) -> pd.DataFrame:
    """Add up round rows into one row per fight (r_* and b_* totals)."""
    rd = rounds.copy()
    for side in ("r", "b"):
        rd[f"{side}_ctrl_seconds"] = clock_to_seconds(rd[f"{side}_ctrl"])
    cols = [f"{side}_{c}" for c in ROUND_STATS for side in ("r", "b")]
    g = rd.groupby("fight_id")
    totals = g[cols].sum()
    # Control time: if any round is missing it, the fight total is unknown
    # (don't silently treat missing as 0 seconds).
    for side in ("r", "b"):
        c = f"{side}_ctrl_seconds"
        totals[c] = g[c].sum().where(g[c].count() == g.size())
    totals["rounds_with_stats"] = g.size()
    return totals.reset_index()


def build_fights(events: pd.DataFrame, raw: Path = RAW) -> pd.DataFrame:
    fi = pd.read_csv(raw / "fight.csv")
    rd = pd.read_csv(raw / "round.csv")

    df = fi.merge(events, on="event_id", how="left", validate="many_to_one")
    df = df[df["is_ufc"]].drop(columns="is_ufc")

    for c in ("weight_class", "method", "result_status", "time_format"):
        df[c] = df[c].str.strip()
    df = df.rename(columns={"round": "finish_round"})
    df["finish_time_seconds"] = clock_to_seconds(df["time"])
    df["seconds_fought"] = [
        seconds_fought(tf, r, s)
        for tf, r, s in zip(df["time_format"], df["finish_round"], df["finish_time_seconds"])
    ]
    # Label: 1 = red won, 0 = blue won, empty = draw / no contest.
    df["r_win"] = (df["winner_id"] == df["r_id"]).astype(float)
    df.loc[df["winner_id"].isna(), "r_win"] = float("nan")

    df = df.merge(fight_totals(rd), on="fight_id", how="left", validate="one_to_one")
    # Stats are trustworthy only if we have one stats row per round fought.
    df["has_stats"] = df["rounds_with_stats"].eq(df["finish_round"])
    stat_cols = [c for c in df.columns if c.startswith(("r_", "b_")) and c not in ("r_id", "b_id", "r_win")]
    df.loc[~df["has_stats"], stat_cols] = float("nan")

    keep = [
        "fight_id", "event_id", "event_name", "date", "weight_class", "title_fight",
        "r_id", "b_id", "winner_id", "r_win", "result_status", "method",
        "finish_round", "finish_time_seconds", "time_format", "seconds_fought",
        "has_stats",
    ] + stat_cols
    return df[keep].sort_values(["date", "fight_id"]).reset_index(drop=True)


def build_fighters(fight_ids: pd.Series, raw: Path = RAW) -> pd.DataFrame:
    fr = pd.read_csv(raw / "fighter.csv")
    fr = fr[fr["fighter_id"].isin(fight_ids)]
    out = pd.DataFrame({
        "fighter_id": fr["fighter_id"],
        "name": fr["fighter_name"].str.strip(),
        "height_in": height_to_inches(fr["height"]),
        "reach_in": fr["reach_inches"],
        "stance": fr["stance"].str.strip(),
        "dob": pd.to_datetime(fr["dob"], format="%Y-%m-%d", errors="coerce"),
    })
    return out.sort_values("name").reset_index(drop=True)


def check(fights: pd.DataFrame, fighters: pd.DataFrame) -> None:
    """Fail loudly if the cleaned data breaks basic rules."""
    assert fights["fight_id"].is_unique, "duplicate fight_id"
    assert fighters["fighter_id"].is_unique, "duplicate fighter_id"
    assert (fights["r_id"] != fights["b_id"]).all(), "fighter fought themselves"
    won = fights["winner_id"].notna()
    assert fights.loc[won, "winner_id"].isin(pd.concat([fights["r_id"], fights["b_id"]])).all()
    assert (fights.loc[won, "result_status"] == "win").all(), "winner on a non-win result"
    ids = pd.concat([fights["r_id"], fights["b_id"]])
    assert ids.isin(fighters["fighter_id"]).all(), "fight references unknown fighter"
    assert (fights["seconds_fought"].dropna() > 0).all(), "non-positive fight duration"


def main(raw: Path = RAW, out: Path = OUT) -> None:
    """Folders default to data/raw and data/processed (refresh_data.py passes others)."""
    out.mkdir(parents=True, exist_ok=True)
    events = load_events(raw)

    excluded = events.loc[~events["is_ufc"], "event_name"]
    lookalike = excluded[excluded.str.contains(r"UFC|Ultimate|DWCS|Contender", case=False)]
    print(f"Events: {events['is_ufc'].sum()} UFC kept, {len(excluded)} excluded")
    print("Excluded events that mention UFC/Ultimate/DWCS (check these):")
    for name in sorted(lookalike.unique()):
        print("   -", name)

    fights = build_fights(events, raw)
    fighters = build_fighters(pd.concat([fights["r_id"], fights["b_id"]]), raw)
    check(fights, fighters)

    fights.to_csv(out / "fights.csv", index=False)
    fighters.to_csv(out / "fighters.csv", index=False)

    print(f"\nfights.csv:   {len(fights):,} UFC fights, {fights['date'].min():%Y-%m-%d} to {fights['date'].max():%Y-%m-%d}")
    print("  outcomes:", fights["result_status"].value_counts().to_dict())
    print(f"  with full round stats: {fights['has_stats'].sum():,}; "
          f"seconds_fought known: {fights['seconds_fought'].notna().sum():,}; "
          f"control time known: {fights['r_ctrl_seconds'].notna().sum():,}")
    print(f"  red corner win rate: {fights['r_win'].mean():.1%}")
    print(f"fighters.csv: {len(fighters):,} fighters; missing reach {fighters['reach_in'].isna().sum():,}, "
          f"height {fighters['height_in'].isna().sum():,}, dob {fighters['dob'].isna().sum():,}")


if __name__ == "__main__":
    main()
