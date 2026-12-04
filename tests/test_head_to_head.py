"""Tests for the head-to-head section (src/head_to_head.py). Synthetic fights only."""

import pandas as pd
import pytest

from src import head_to_head as h2h

NAMES = pd.Series({"A": "Ann", "B": "Bea", "X": "Xia", "Y": "Yu", "Z": "Zoe", "Q": "Quinn"})
AS_OF = pd.Timestamp("2024-01-01")


def fight(date, r, b, winner, status="win", method="KO/TKO", rnd=1):
    return {"date": pd.Timestamp(date), "event_name": f"UFC {date}", "r_id": r, "b_id": b,
            "winner_id": winner, "result_status": status, "method": method, "finish_round": rnd}


FIGHTS = pd.DataFrame([
    fight("2020-01-01", "A", "B", "A", method="Submission", rnd=2),       # meeting 1: A won
    fight("2021-01-01", "B", "A", None, status="no_contest", method="Overturned", rnd=3),  # meeting 2: NC
    fight("2020-06-01", "A", "X", "A"),                                   # X: A won
    fight("2020-07-01", "X", "B", "X", method="Decision - Unanimous", rnd=3),  # X: B lost
    fight("2021-06-01", "Y", "A", "Y"),                                   # Y: A lost
    fight("2022-06-01", "A", "Y", None, status="no_contest", method="Could Not Continue"),  # Y: A NC
    fight("2022-01-01", "B", "Y", "B"),                                   # Y: B won
    fight("2022-03-01", "Z", "A", None, status="draw", method="Decision - Split", rnd=3),  # Z only A
    # On the as-of date and after: must never appear.
    fight("2024-01-01", "A", "B", "B"),
    fight("2024-01-01", "A", "Q", "A"),
    fight("2024-02-01", "B", "Q", "B"),
    fight("2024-02-01", "B", "Z", "B"),
])


def test_past_meetings_only_before_as_of():
    m = h2h.past_meetings(FIGHTS, NAMES, "A", "B", AS_OF)
    assert m["Date"].tolist() == ["01 Jan 2020", "01 Jan 2021"]
    assert m["Winner"].tolist() == ["Ann", "No contest"]
    assert m["Method"].tolist() == ["Submission", "Overturned"]
    assert m["Round"].tolist() == ["2", "3"]
    assert list(m.columns) == ["Date", "Event", "Winner", "Method", "Round"]
    # Moving the date back removes the later meeting; the as-of day itself is excluded.
    assert len(h2h.past_meetings(FIGHTS, NAMES, "A", "B", "2020-01-01")) == 0
    assert len(h2h.past_meetings(FIGHTS, NAMES, "A", "B", "2020-01-02")) == 1


def test_common_opponents_only_before_as_of():
    rows = h2h.common_opponents(FIGHTS, "A", "B", AS_OF)
    assert (rows["date"] < AS_OF).all()
    assert set(rows["opponent_id"]) == {"X", "Y"}           # not Q or Z (shared only from 2024)
    assert not rows["opponent_id"].isin(["A", "B"]).any()   # their own meetings are not "common"
    assert h2h.opponents_counts(rows) == {"a_wins": 1, "a_fights": 2, "b_wins": 1, "b_fights": 2}
    later = h2h.common_opponents(FIGHTS, "A", "B", "2030-01-01")
    assert set(later["opponent_id"]) == {"Q", "X", "Y", "Z"}


def test_common_opponents_table_and_summary():
    rows = h2h.common_opponents(FIGHTS, "A", "B", AS_OF)
    t = h2h.opponents_table(rows, NAMES, "Ann", "Bea")
    assert t.loc[1, "Ann's result"].endswith("Could not continue, R1 (2022)")
    assert t["Opponent"].tolist() == ["Xia", "Yu"]
    assert t.loc[0, "Ann's result"] == "Won – KO/TKO, R1 (2020)"
    assert t.loc[0, "Bea's result"] == "Lost – Unanimous decision, R3 (2020)"
    assert t.loc[1, "Ann's result"] == "Lost – KO/TKO, R1 (2021); No contest – Could not continue, R1 (2022)"
    s = h2h.opponents_summary(rows, "Ann", "Bea")
    assert s == "Against common opponents: Ann won 1 of 2, Bea won 1 of 2 (no contests not counted)."


@pytest.mark.parametrize("as_of", [AS_OF, "2021-06-02", "2030-01-01"])
def test_swapping_fighters_swaps_results(as_of):
    m_ab = h2h.past_meetings(FIGHTS, NAMES, "A", "B", as_of)
    m_ba = h2h.past_meetings(FIGHTS, NAMES, "B", "A", as_of)
    pd.testing.assert_frame_equal(m_ab, m_ba)               # same fights, winner named not sided

    ab = h2h.common_opponents(FIGHTS, "A", "B", as_of)
    ba = h2h.common_opponents(FIGHTS, "B", "A", as_of)
    flip = ba.assign(side=ba["side"].map({"a": "b", "b": "a"}))
    key = ["opponent_id", "side", "date"]
    pd.testing.assert_frame_equal(ab.sort_values(key).reset_index(drop=True),
                                  flip.sort_values(key).reset_index(drop=True))

    c_ab, c_ba = h2h.opponents_counts(ab), h2h.opponents_counts(ba)
    assert (c_ab["a_wins"], c_ab["a_fights"]) == (c_ba["b_wins"], c_ba["b_fights"])
    assert (c_ab["b_wins"], c_ab["b_fights"]) == (c_ba["a_wins"], c_ba["a_fights"])

    t_ab = h2h.opponents_table(ab, NAMES, "Ann", "Bea")
    t_ba = h2h.opponents_table(ba, NAMES, "Bea", "Ann")
    pd.testing.assert_frame_equal(t_ab, t_ba[t_ab.columns])


def test_short_method_labels():
    assert h2h.short_method("Decision - Unanimous") == "Unanimous decision"
    assert h2h.short_method("TKO - Doctor's Stoppage") == "Doctor stoppage"
    assert h2h.short_method("KO/TKO") == "KO/TKO"          # unlisted methods unchanged
    assert h2h.short_method(None) == "–"


def test_no_meetings_message():
    m = h2h.past_meetings(FIGHTS, NAMES, "A", "Z", "2022-01-01")
    assert m.empty and list(m.columns) == ["Date", "Event", "Winner", "Method", "Round"]
    assert h2h.meetings_summary(m, "Ann", "Zoe") == "Ann and Zoe have not fought each other before this date."
    met = h2h.past_meetings(FIGHTS, NAMES, "A", "B", AS_OF)
    assert h2h.meetings_summary(met, "Ann", "Bea") == "They have met 2 times before this date."


def test_no_common_opponents_message():
    rows = h2h.common_opponents(FIGHTS, "A", "B", "2020-07-01")   # B's X fight is on that day
    assert rows.empty
    assert h2h.opponents_table(rows, NAMES, "Ann", "Bea").empty
    assert h2h.opponents_summary(rows, "Ann", "Bea") == \
        "Ann and Bea have no common opponents before this date."
    unknown = h2h.common_opponents(FIGHTS, "A", "nobody", AS_OF)  # fighter with no fights
    assert unknown.empty
