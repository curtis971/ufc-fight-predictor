"""Tests for the Fighters tab (src/profiles.py). Synthetic fights only."""

import numpy as np
import pandas as pd
import pytest

from src import profiles
from src.features import current_stats
from src.fight_card import roster

AS_OF = pd.Timestamp("2024-01-01")
STAT_COLS = [f"{s}_{c}" for s in ("r", "b") for c in (
    "kd", "sig_landed", "sig_atmp", "td_success", "td_atmp", "sub_att")]


def fight(n, date, r, b, winner, status="win", wc="Lightweight", method="KO/TKO", rnd=1):
    row = {"fight_id": f"f{n}", "event_name": f"UFC {date}", "date": pd.Timestamp(date),
           "weight_class": wc, "title_fight": 0, "r_id": r, "b_id": b, "winner_id": winner,
           "r_win": 1.0 if winner == r else 0.0 if winner == b else np.nan,
           "result_status": status, "method": method, "finish_round": rnd,
           "seconds_fought": 300.0, "has_stats": True}
    return row | dict.fromkeys(STAT_COLS, 1.0)


FIGHTS = pd.DataFrame([
    fight(1, "2020-01-01", "A", "B", "A"),
    fight(2, "2020-01-01", "C", "D", "C"),
    fight(3, "2020-06-01", "A", "C", "C", method="Submission", rnd=2),
    fight(4, "2021-01-01", "B", "D", None, status="draw", method="Decision - Split", rnd=3),
    fight(5, "2021-06-01", "A", "D", None, status="no_contest", method="Overturned"),
    fight(6, "2022-01-01", "A", "B", "A"),
    fight(7, "2022-01-01", "C", "E", "C"),            # E: debut, then inactive
    fight(8, "2023-03-01", "A", "C", "A"),
    fight(9, "2023-05-01", "F", "G", "F", wc="Women's Flyweight"),
    fight(10, "2023-09-01", "B", "D", "B"),
    # On the as-of date and after: must never count.
    fight(11, "2024-01-01", "A", "B", "B"),
    fight(12, "2024-03-01", "C", "D", "D"),
    fight(13, "2024-03-01", "E", "F", "E"),
])
FIGHTERS = pd.DataFrame({
    "fighter_id": list("ABCDEFG"),
    "name": ["Ann", "Bea", "Cat", "Dee", "Eve", "Fay", "Gia"],
    "height_in": 66.0, "reach_in": 68.0, "stance": "Orthodox",
    "dob": pd.Timestamp("1995-01-01"),
})
NAMES = FIGHTERS.set_index("fighter_id")["name"]


def flipped_from(fights, when):
    """Every result on or after `when` reversed (wins swapped, draws/NCs made wins)."""
    s = fights.copy()
    later = s["date"] >= when
    s.loc[later, "winner_id"] = np.where(s.loc[later, "winner_id"] == s.loc[later, "r_id"],
                                         s.loc[later, "b_id"], s.loc[later, "r_id"])
    s.loc[later, "result_status"] = "win"
    return s


def test_history_ends_on_the_prediction_rating():
    stats = current_stats(FIGHTS, FIGHTERS, AS_OF).set_index("fighter_id")["glicko"]
    for fid in stats.index:
        hist = profiles.rating_history(FIGHTS, NAMES, fid, AS_OF)
        assert hist["rating"].iloc[-1] == pytest.approx(stats[fid]), fid
        assert hist["date"].max() < AS_OF


def test_history_rows():
    hist = profiles.rating_history(FIGHTS, NAMES, "A", AS_OF)
    assert hist["opponent"].tolist() == ["Bea", "Cat", "Dee", "Bea", "Cat"]
    assert hist["result"].tolist() == ["Win", "Loss", "No contest", "Win", "Win"]
    r = hist["rating"].tolist()
    assert r[0] > 1500 and r[1] < r[0] and r[2] == r[1] and r[3] > r[2]   # NC changes nothing


def test_later_results_change_no_rating_shown():
    s = flipped_from(FIGHTS, AS_OF)
    for fid in ("A", "B", "C", "D", "E", "F"):
        pd.testing.assert_frame_equal(profiles.rating_history(FIGHTS, NAMES, fid, AS_OF),
                                      profiles.rating_history(s, NAMES, fid, AS_OF))
    for div in ("Lightweight", "Women's Flyweight"):
        pd.testing.assert_frame_equal(
            profiles.leaderboard(roster(FIGHTS, FIGHTERS, AS_OF), profiles.records(FIGHTS, AS_OF), div, AS_OF),
            profiles.leaderboard(roster(s, FIGHTERS, AS_OF), profiles.records(s, AS_OF), div, AS_OF))
    pd.testing.assert_frame_equal(profiles.records(FIGHTS, AS_OF), profiles.records(s, AS_OF))
    # ...but a later date does see them.
    later = AS_OF + pd.Timedelta(days=100)
    assert not profiles.rating_history(FIGHTS, NAMES, "A", later).equals(
        profiles.rating_history(s, NAMES, "A", later))


def test_records_keep_no_contests_separate():
    rec = profiles.records(FIGHTS, AS_OF)
    assert rec.loc["A", "record"] == "3-1-0, 1 NC"
    assert rec.loc["D", "record"] == "0-2-1, 1 NC"
    assert rec.loc["B", "record"] == "1-2-1"


def test_leaderboard_active_only_and_sorted():
    people = roster(FIGHTS, FIGHTERS, AS_OF).reset_index()
    board = profiles.leaderboard(people, profiles.records(FIGHTS, AS_OF), "Lightweight", AS_OF)
    # E last fought 2022-01-01: 730 days before AS_OF, so not active.
    assert set(board["Fighter"]) == {"Ann", "Bea", "Cat", "Dee"}
    assert board["Rank"].tolist() == [1, 2, 3, 4]
    assert board["Rating"].is_monotonic_decreasing
    assert list(board.columns) == ["Rank", "Fighter", "Rating", "UFC record", "Last fight"]
    assert profiles.division_rank(people, "E", AS_OF) is None
    rank, n = profiles.division_rank(people, "A", AS_OF)
    assert n == 4 and board.loc[rank - 1, "Fighter"] == "Ann"


def test_leaderboard_activity_cutoff_is_540_days():
    people = roster(FIGHTS, FIGHTERS, AS_OF).reset_index()
    e_last = pd.Timestamp("2022-01-01")
    just_in = e_last + pd.Timedelta(days=profiles.ACTIVE_DAYS)
    assert "Eve" in profiles.active_ranking(people, "Lightweight", just_in)["name"].tolist()
    assert "Eve" not in profiles.active_ranking(
        people, "Lightweight", just_in + pd.Timedelta(days=1))["name"].tolist()


def test_leaderboard_top_n():
    people = roster(FIGHTS, FIGHTERS, AS_OF).reset_index()
    board = profiles.leaderboard(people, profiles.records(FIGHTS, AS_OF), "Lightweight", AS_OF, top=2)
    assert board["Rank"].tolist() == [1, 2]


def test_empty_division():
    people = roster(FIGHTS, FIGHTERS, AS_OF).reset_index()
    recs = profiles.records(FIGHTS, AS_OF)
    for div in ("Heavyweight", "Women's Flyweight"):   # nobody / nobody active (F, G fought 2023-05)
        board = profiles.leaderboard(people, recs, div, pd.Timestamp("2025-06-01"))
        assert board.empty and list(board.columns) == ["Rank", "Fighter", "Rating", "UFC record", "Last fight"]


def test_last_fights_newest_first():
    last = profiles.last_fights(FIGHTS, NAMES, "A", AS_OF, n=3)
    assert last["Date"].tolist() == ["01 Mar 2023", "01 Jan 2022", "01 Jun 2021"]
    assert last["Result"].tolist() == ["Win", "Win", "No contest"]
    assert last.columns.tolist() == ["Date", "Opponent", "Result", "Method", "Round"]
