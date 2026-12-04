"""Results helper: find real results for pending journal predictions in the current data.

Read-only until you confirm. `propose` looks up each pending journal fight (no winner
recorded) in data/processed/fights.csv: the same two fighters, a fight date within
3 days of the saved one. It only PROPOSES a winner. `write_confirmed` writes the rows
the user ticked, after checking each is still pending and the winner is one of its
two fighters; the journal's usual backup runs first. Nothing is written automatically.

Names are matched exactly (case, accents and spacing ignored), never guessed: a name
that isn't in the data, a name shared by two fighters with a fight each, or two
matching fights in the window leave the prediction pending, with the reason shown.
"""

from pathlib import Path

import pandas as pd

from src import journal
from src.fight_card import NameIndex, normalize_name

WINDOW_DAYS = 3
MATCH, NO_MATCH, AMBIGUOUS = "match", "no match", "ambiguous"
COLUMNS = ["row", "fighter_a", "fighter_b", "fight_date", "status", "result", "proposed_winner",
           "data_date", "reason"]


def _ids(index: NameIndex, name: str) -> list[str]:
    return sorted(index.by_norm.get(normalize_name(name), []))


def _result_text(fight: pd.Series, names: dict) -> tuple[str, str]:
    """(plain result, value for the journal's actual_winner) for one data fight."""
    method = str(fight.get("method") or "").strip()
    how = f" ({method})" if method and method.lower() != "nan" else ""
    if pd.notna(fight["winner_id"]):
        who = names[fight["winner_id"]]
        return f"{who} won{how}", who
    status = str(fight.get("result_status", ""))
    label = "Draw" if status == "draw" else "No contest" if status == "no_contest" else "No winner"
    return f"{label}{how}", journal.DRAW


def propose(log: pd.DataFrame, fights: pd.DataFrame, fighters: pd.DataFrame,
            window_days: int = WINDOW_DAYS) -> pd.DataFrame:
    """One row per pending journal prediction: status (match / no match / ambiguous),
    the result found and the proposed actual_winner (a journal fighter's name, or
    journal.DRAW for a draw or no contest), or the reason nothing is proposed.
    Reads only; writes nothing."""
    index = NameIndex(fighters[["fighter_id", "name"]])
    data_end = fights["date"].max()
    rows = []
    for i, r in journal.pending(log).iterrows():
        out = {"row": i, "fighter_a": r["fighter_a"], "fighter_b": r["fighter_b"],
               "fight_date": r["fight_date"], "status": NO_MATCH, "result": "", "proposed_winner": "",
               "data_date": "", "reason": ""}
        rows.append(out)
        try:
            when = pd.Timestamp(r["fight_date"])
        except (ValueError, TypeError):
            out["reason"] = f"fight date {r['fight_date']!r} isn't a date"
            continue
        a_ids, b_ids = _ids(index, r["fighter_a"]), _ids(index, r["fighter_b"])
        missing = [n for n, ids in ((r["fighter_a"], a_ids), (r["fighter_b"], b_ids)) if not ids]
        if missing:
            out["reason"] = "not in the data under this exact name: " + ", ".join(map(str, missing))
            continue
        near = fights[(fights["date"] - when).abs() <= pd.Timedelta(days=window_days)]
        found = near[(near["r_id"].isin(a_ids) & near["b_id"].isin(b_ids))
                     | (near["r_id"].isin(b_ids) & near["b_id"].isin(a_ids))]
        if found.empty:
            out["reason"] = (f"the data (up to {data_end:%Y-%m-%d}) has no fight between them within "
                             f"{window_days} days of {when:%Y-%m-%d}")
            if when > data_end:
                out["reason"] += ": refresh the data after the event"
            continue
        if len(found) > 1:
            out["status"] = AMBIGUOUS
            out["reason"] = (f"{len(found)} fights between fighters with these names within {window_days} days; "
                             "record this one by hand")
            continue
        fight = found.iloc[0]
        a_id = fight["r_id"] if fight["r_id"] in a_ids else fight["b_id"]
        b_id = fight["b_id"] if a_id == fight["r_id"] else fight["r_id"]
        text, winner = _result_text(fight, {a_id: r["fighter_a"], b_id: r["fighter_b"]})
        out.update(status=MATCH, result=text, proposed_winner=winner, data_date=f"{fight['date']:%Y-%m-%d}")
    return pd.DataFrame(rows, columns=COLUMNS)


def write_confirmed(confirmed: list[tuple[int, str, str, str]], path: Path | None = None) -> tuple[int, list[str]]:
    """Write the ticked proposals: (row, fighter_a, fighter_b, winner) each. A row is
    written only if it is still pending and still holds the same two fighters, and the
    winner is one of them or journal.DRAW. One save (so one backup) for the batch.
    Returns (rows written, reasons for any rows not written). Nothing ticked: nothing written."""
    if not confirmed:
        return 0, []
    log = journal.load(path)
    written, refused = 0, []
    for row, a, b, winner in confirmed:
        if row not in log.index or (log.at[row, "fighter_a"], log.at[row, "fighter_b"]) != (a, b):
            refused.append(f"row {row}: the journal changed since the check; run it again")
        elif str(log.at[row, "actual_winner"]) != "":
            refused.append(f"row {row} ({a} vs {b}): already has a result")
        elif winner not in (a, b, journal.DRAW):
            refused.append(f"row {row} ({a} vs {b}): {winner!r} is not in this fight")
        else:
            log.at[row, "actual_winner"] = winner
            written += 1
    if written:
        journal.save(log, path)
    return written, refused
