"""Head-to-head context for the app: past meetings and common opponents.

Context only - the model does not use any of this. Like every other number in
the app, only fights strictly before the "Stats as of" date are included.
"""

import pandas as pd

RESULT = {"W": "Won", "L": "Lost", "D": "Draw", "NC": "No contest"}
# Shorter display labels so the tables fit; any method not listed is shown as is.
SHORT_METHOD = {
    "Decision - Unanimous": "Unanimous decision",
    "Decision - Split": "Split decision",
    "Decision - Majority": "Majority decision",
    "TKO - Doctor's Stoppage": "Doctor stoppage",
    "Could Not Continue": "Could not continue",
}


def short_method(method) -> str:
    return "–" if pd.isna(method) else SHORT_METHOD.get(method, method)


def _before(fights: pd.DataFrame, as_of) -> pd.DataFrame:
    return fights[fights["date"] < pd.Timestamp(as_of)]


def _round(v) -> str:
    return "–" if pd.isna(v) else f"{v:.0f}"


def fighter_results(fights: pd.DataFrame, fighter_id: str, as_of) -> pd.DataFrame:
    """One row per fight of `fighter_id` before `as_of`, from their side:
    date, event, opponent_id, result (W/L/D/NC), method, round. Oldest first."""
    past = _before(fights, as_of)
    sides = []
    for me, op in (("r", "b"), ("b", "r")):
        mine = past[past[f"{me}_id"] == fighter_id]
        result = pd.Series("L", index=mine.index)
        result[mine["winner_id"] == fighter_id] = "W"
        result[mine["result_status"] == "draw"] = "D"
        result[mine["result_status"] == "no_contest"] = "NC"
        sides.append(pd.DataFrame({
            "date": mine["date"], "event": mine["event_name"], "opponent_id": mine[f"{op}_id"],
            "result": result, "method": mine["method"], "round": mine["finish_round"],
        }))
    return pd.concat(sides).sort_values("date", kind="mergesort").reset_index(drop=True)


def past_meetings(fights: pd.DataFrame, names: pd.Series, a_id: str, b_id: str, as_of) -> pd.DataFrame:
    """Earlier fights between A and B (oldest first): Date, Event, Winner, Method, Round.
    `names` maps fighter_id -> name."""
    rows = fighter_results(fights, a_id, as_of)
    rows = rows[rows["opponent_id"] == b_id]
    winner = rows["result"].map({"W": names.get(a_id, "A"), "L": names.get(b_id, "B"),
                                 "D": "Draw", "NC": "No contest"})
    return pd.DataFrame({
        "Date": rows["date"].dt.strftime("%d %b %Y"), "Event": rows["event"], "Winner": winner,
        "Method": rows["method"].map(short_method), "Round": rows["round"].map(_round),
    }).reset_index(drop=True)


def common_opponents(fights: pd.DataFrame, a_id: str, b_id: str, as_of) -> pd.DataFrame:
    """Every fight A or B had against an opponent both have faced before `as_of`.
    Columns: opponent_id, side ('a' or 'b'), date, result, method, round.
    A and B's fights against each other are not included."""
    a = fighter_results(fights, a_id, as_of).assign(side="a")
    b = fighter_results(fights, b_id, as_of).assign(side="b")
    shared = (set(a["opponent_id"]) & set(b["opponent_id"])) - {a_id, b_id}
    rows = pd.concat([a, b], ignore_index=True)
    rows = rows[rows["opponent_id"].isin(shared)]
    return rows[["opponent_id", "side", "date", "result", "method", "round"]].reset_index(drop=True)


def _cell(fights: pd.DataFrame) -> str:
    return "; ".join(f"{RESULT[r]} – {short_method(m)}, R{_round(rd)} ({d:%Y})"
                     for d, r, m, rd in zip(fights["date"], fights["result"], fights["method"], fights["round"]))


def opponents_table(rows: pd.DataFrame, names: pd.Series, a_name: str, b_name: str) -> pd.DataFrame:
    """One line per common opponent (alphabetical): Opponent, A's result(s), B's result(s)."""
    out = []
    for opp, g in rows.groupby("opponent_id"):
        out.append({"Opponent": names.get(opp, opp),
                    f"{a_name}'s result": _cell(g[g["side"] == "a"]),
                    f"{b_name}'s result": _cell(g[g["side"] == "b"])})
    cols = ["Opponent", f"{a_name}'s result", f"{b_name}'s result"]
    return pd.DataFrame(out, columns=cols).sort_values("Opponent", kind="mergesort").reset_index(drop=True)


def opponents_counts(rows: pd.DataFrame) -> dict:
    """Wins and fights against common opponents per side; no contests are skipped
    (draws count as a fight not won)."""
    scored = rows[rows["result"] != "NC"]
    return {f"{s}_{k}": int(v) for s in ("a", "b") for k, v in (
        ("wins", (scored[scored["side"] == s]["result"] == "W").sum()),
        ("fights", (scored["side"] == s).sum()))}


def opponents_summary(rows: pd.DataFrame, a_name: str, b_name: str) -> str:
    if rows.empty:
        return f"{a_name} and {b_name} have no common opponents before this date."
    c = opponents_counts(rows)
    text = f"Against common opponents: {a_name} won {c['a_wins']} of {c['a_fights']}, " \
           f"{b_name} won {c['b_wins']} of {c['b_fights']}"
    if (rows["result"] == "NC").any():
        text += " (no contests not counted)"
    return text + "."


def meetings_summary(meetings: pd.DataFrame, a_name: str, b_name: str) -> str:
    if meetings.empty:
        return f"{a_name} and {b_name} have not fought each other before this date."
    n = len(meetings)
    return f"They have met {n} time{'s' if n > 1 else ''} before this date."
