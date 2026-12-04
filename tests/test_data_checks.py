"""Tests for src/data_checks.py: each check catches a problem planted in small
synthetic data, a clean dataset has no findings, and nothing is ever written to
the data. Temporary folders only.

Run from the project folder:  python -m pytest tests/test_data_checks.py
"""

import datetime as dt

import pandas as pd
import pytest

from src import data_checks as dc

TODAY = dt.date(2026, 11, 29)


def clean_data() -> dict:
    event = pd.DataFrame({"event_id": ["e1", "e2"], "event_name": ["UFC 1", "UFC 2"],
                          "date": ["2020-01-01", "2021-01-01"], "location": ["", ""]})
    fighter = pd.DataFrame({
        "fighter_id": ["a", "b", "c", "d"], "fighter_name": ["Ann Alpha", "Bea Bravo", "Cat Charlie", "Dee Delta"],
        "height": ["5' 6\"", "5' 7\"", "", "6' 0\""], "reach_inches": ["66", "68", "", "74"],
        "dob": ["1990-01-01", "1991-01-01", "", "1985-05-05"], "stance": ["Orthodox"] * 4})
    fight = pd.DataFrame({
        "event_id": ["e1", "e1", "e2"], "fight_id": ["f1", "f2", "f3"],
        "r_id": ["a", "c", "a"], "b_id": ["b", "d", "d"], "winner_id": ["a", "d", ""],
        "result_status": ["win", "win", "draw"], "round": ["3", "1", "5"],
        "time_format": ["3 Rnd (5-5-5)", "3 Rnd (5-5-5)", "5 Rnd (5-5-5-5-5)"]})
    return {"event": event, "fight": fight, "fighter": fighter}


def all_findings(d):
    return {k: len(v) for k, v in dc.run_checks(d, TODAY).items()}


def test_clean_data_has_no_findings():
    assert all(n == 0 for n in all_findings(clean_data()).values()), all_findings(clean_data())


def test_duplicate_fight_id_and_repeated_pair_are_caught():
    d = clean_data()
    d["fight"] = pd.concat([d["fight"], d["fight"].iloc[[0]]], ignore_index=True)          # f1 twice
    found = dc.duplicate_fights(d)
    assert "fight id listed 2 times" in set(found["kind"])
    d = clean_data()
    d["fight"] = pd.concat([d["fight"], d["fight"].iloc[[0]].assign(fight_id="f9", r_id="b", b_id="a")])
    found = dc.duplicate_fights(d)
    assert set(found["fight_id"]) == {"f1", "f9"} and found["kind"].str.contains("same two fighters").all()


def test_same_fighter_on_both_sides_is_caught():
    d = clean_data()
    d["fight"].loc[1, "b_id"] = "c"
    assert dc.same_fighter_both_sides(d)["fight_id"].tolist() == ["f2"]


@pytest.mark.parametrize("column, value, kind", [
    ("height", "4' 2\"", "height"), ("height", "-5' 6\"", "height"), ("height", "9' 9\"", "height"),
    ("reach_inches", "-66", "reach"), ("reach_inches", "200", "reach"), ("reach_inches", "abc", "reach"),
])
def test_impossible_fighter_values_are_caught(column, value, kind):
    d = clean_data()
    d["fighter"].loc[0, column] = value
    fighters, _ = dc.impossible_values(d)
    assert fighters["kind"].tolist() == [kind] and fighters["fighter_id"].tolist() == ["a"]


@pytest.mark.parametrize("change, kind", [
    ({"round": "0"}, "round 0 (impossible)"),
    ({"round": "9", "time_format": ""}, "round 9 (impossible)"),
    ({"round": "4"}, "ended in round 4 of 3 scheduled"),
])
def test_impossible_rounds_are_caught(change, kind):
    d = clean_data()
    for k, v in change.items():
        d["fight"].loc[0, k] = v
    _, fights = dc.impossible_values(d)
    assert kind in set(fights["kind"]) and set(fights["fight_id"]) == {"f1"}


def test_allowed_rounds_are_not_flagged():
    d = clean_data()
    d["fight"].loc[0, ["round", "time_format"]] = ["3", "1 Rnd + 2OT (15-3-3)"]
    d["fight"].loc[1, ["round", "time_format"]] = ["6", "Unlimited Rnd (10)"]
    d["fight"].loc[2, ["round", "time_format"]] = ["4", "3 Rnd + OT (5-5-5-5)"]
    assert dc.impossible_values(d)[1].empty
    assert dc.scheduled_rounds("1 Rnd + 2OT (15-3-3)") == 3 and dc.scheduled_rounds("No Time Limit") is None


def test_impossible_age_is_caught():
    d = clean_data()
    d["fighter"].loc[1, "dob"] = "2017-06-01"            # aged 2.6 at the fight
    _, fights = dc.impossible_values(d)
    assert fights["kind"].tolist() == ["age at fight time"] and fights["fight_id"].tolist() == ["f1"]


def test_future_fight_is_caught():
    d = clean_data()
    d["event"].loc[1, "date"] = "2027-03-01"
    assert dc.future_fights(d, TODAY)["fight_id"].tolist() == ["f3"]


def test_winner_problems_are_caught():
    d = clean_data()
    d["fight"].loc[0, "winner_id"] = "zzz"               # a win for someone not in the fight
    d["fight"].loc[2, "winner_id"] = "a"                 # a draw with a winner
    found = dc.winner_problems(d).set_index("fight_id")["kind"]
    assert found["f1"] == "result is a win but the winner is neither fighter"
    assert found["f3"] == "draw / no contest with a winner recorded"


def test_name_variants_are_caught():
    d = clean_data()
    d["fighter"] = pd.concat([d["fighter"], pd.DataFrame({
        "fighter_id": ["a2", "b2"], "fighter_name": ["Ann  ALPHA.", "Bea Bravoo"],
        "height": ["", ""], "reach_inches": ["", ""], "dob": ["1990-01-01", ""], "stance": ["", ""]})])
    d["fight"] = pd.concat([d["fight"], pd.DataFrame({
        "event_id": ["e2", "e2"], "fight_id": ["f4", "f5"], "r_id": ["a2", "b2"], "b_id": ["c", "c"],
        "winner_id": ["a2", "b2"], "result_status": ["win", "win"], "round": ["1", "1"],
        "time_format": ["3 Rnd (5-5-5)"] * 2})])
    v = dc.name_variants(d).set_index("ids")
    assert v.loc["a / a2", "how"] == "same name" and v.loc["a / a2", "date of birth"] == "same"
    assert v.loc["b / b2", "how"] == "nearly the same name"


def test_main_never_changes_the_data(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    d = clean_data()
    d["fighter"].loc[0, "height"] = "4' 0\""
    for name, df in d.items():
        df.to_csv(raw / f"{name}.csv", index=False)
    before = {p.name: p.read_bytes() for p in raw.iterdir()}
    out = tmp_path / "report.md"
    assert dc.main(["--raw", str(raw), "--out", str(out)]) == 0
    assert {p.name: p.read_bytes() for p in raw.iterdir()} == before
    assert "Impossible fighter values" in out.read_text(encoding="utf-8")
