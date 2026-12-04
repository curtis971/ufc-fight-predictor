"""Results helper: propose winners for pending journal predictions; write only what's confirmed.

Synthetic fights and temporary journals (UFC_JOURNAL_PATH); the real
data/predictions.csv is never touched.
Run from the project folder:  python -m pytest tests/test_results_helper.py
"""

import datetime as dt

import pandas as pd
import pytest

from src import journal
from src import results_helper as rh

FIGHTERS = pd.DataFrame({"fighter_id": ["a1", "b1", "c1", "d1", "e1", "f1", "g1", "g2"],
                         "name": ["Ann Alpha", "Bea Beta", "Cat Gamma", "Dee Delta", "Eve Eps", "Fay Zeta",
                                  "Gus Twin", "Gus Twin"]})


def fight(date, r, b, winner, status="win", method="KO/TKO"):
    return {"date": pd.Timestamp(date), "r_id": r, "b_id": b, "winner_id": winner,
            "result_status": status, "method": method}


FIGHTS = pd.DataFrame([
    fight("2030-01-10", "a1", "b1", "b1", method="Submission"),
    fight("2030-01-10", "c1", "d1", None, status="draw", method="Decision - Split"),
    fight("2030-01-10", "e1", "f1", None, status="no_contest", method="Overturned"),
    fight("2030-03-01", "a1", "c1", "a1"),                       # rematch pair, 1st meeting
    fight("2030-09-01", "a1", "c1", "c1", method="Decision - Unanimous"),   # ... and months later
    fight("2030-04-01", "g1", "e1", "g1"),
    fight("2030-04-02", "g2", "e1", "e1"),                       # same names, a day apart: ambiguous
])


@pytest.fixture
def jpath(tmp_path, monkeypatch):
    path = tmp_path / "predictions.csv"
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(path))
    return path


def make_journal(rows):
    """rows: (fighter_a, fighter_b, fight_date[, winner]) -> a saved journal."""
    for r in rows:
        a, b, d = r[:3]
        journal.add(a, b, dt.date.fromisoformat(d), 0.6, version="v1")
        if len(r) > 3:
            journal.set_result(len(journal.load()) - 1, r[3])
    return journal.load()


def one(props, a, b, date):
    hit = props[(props.fighter_a == a) & (props.fighter_b == b) & (props.fight_date == date)]
    assert len(hit) == 1
    return hit.iloc[0]


def test_exact_match_proposes_the_right_winner_in_either_corner_order(jpath):
    log = make_journal([("Ann Alpha", "Bea Beta", "2030-01-10"), ("bea beta", "ANN ALPHA", "2030-01-10")])
    props = rh.propose(log, FIGHTS, FIGHTERS)
    p = one(props, "Ann Alpha", "Bea Beta", "2030-01-10")
    assert (p.status, p.proposed_winner, p.result) == (rh.MATCH, "Bea Beta", "Bea Beta won (Submission)")
    q = one(props, "bea beta", "ANN ALPHA", "2030-01-10")
    assert q.proposed_winner == "bea beta"        # recorded with the journal's own spelling


@pytest.mark.parametrize("days, matched", [(0, True), (3, True), (-3, True), (4, False), (5, False), (-5, False)])
def test_date_window_is_3_days(jpath, days, matched):
    d = f"{pd.Timestamp('2030-01-10') + pd.Timedelta(days=days):%Y-%m-%d}"
    p = one(rh.propose(make_journal([("Ann Alpha", "Bea Beta", d)]), FIGHTS, FIGHTERS), "Ann Alpha", "Bea Beta", d)
    assert (p.status == rh.MATCH) is matched
    if not matched:
        assert p.proposed_winner == "" and "no fight between them within 3 days" in p.reason


def test_rematch_months_apart_picks_the_right_meeting(jpath):
    log = make_journal([("Cat Gamma", "Ann Alpha", "2030-09-02"), ("Ann Alpha", "Cat Gamma", "2030-03-01")])
    props = rh.propose(log, FIGHTS, FIGHTERS)
    sept = one(props, "Cat Gamma", "Ann Alpha", "2030-09-02")
    march = one(props, "Ann Alpha", "Cat Gamma", "2030-03-01")
    assert (sept.proposed_winner, sept.data_date) == ("Cat Gamma", "2030-09-01")
    assert (march.proposed_winner, march.data_date) == ("Ann Alpha", "2030-03-01")


def test_draw_and_no_contest_are_proposed_as_such(jpath):
    log = make_journal([("Cat Gamma", "Dee Delta", "2030-01-10"), ("Eve Eps", "Fay Zeta", "2030-01-10")])
    props = rh.propose(log, FIGHTS, FIGHTERS)
    draw, nc = one(props, "Cat Gamma", "Dee Delta", "2030-01-10"), one(props, "Eve Eps", "Fay Zeta", "2030-01-10")
    assert (draw.proposed_winner, draw.result) == (journal.DRAW, "Draw (Decision - Split)")
    assert (nc.proposed_winner, nc.result) == (journal.DRAW, "No contest (Overturned)")


def test_unmatched_and_ambiguous_stay_pending_with_a_reason(jpath):
    log = make_journal([("Ann Alfa", "Bea Beta", "2030-01-10"), ("Gus Twin", "Eve Eps", "2030-04-01"),
                        ("Ann Alpha", "Bea Beta", "2031-06-01")])
    props = rh.propose(log, FIGHTS, FIGHTERS)
    typo = one(props, "Ann Alfa", "Bea Beta", "2030-01-10")
    assert typo.status == rh.NO_MATCH and "not in the data under this exact name: Ann Alfa" in typo.reason
    twin = one(props, "Gus Twin", "Eve Eps", "2030-04-01")
    assert twin.status == rh.AMBIGUOUS and twin.proposed_winner == ""
    future = one(props, "Ann Alpha", "Bea Beta", "2031-06-01")
    assert future.reason.endswith("refresh the data after the event")


def test_only_pending_predictions_are_checked(jpath):
    log = make_journal([("Ann Alpha", "Bea Beta", "2030-01-10", "Ann Alpha"), ("Cat Gamma", "Dee Delta", "2030-01-10")])
    assert rh.propose(log, FIGHTS, FIGHTERS)["fighter_a"].tolist() == ["Cat Gamma"]


def test_nothing_is_written_until_confirmed(jpath):
    log = make_journal([("Ann Alpha", "Bea Beta", "2030-01-10"), ("Cat Gamma", "Dee Delta", "2030-01-10")])
    before = jpath.read_bytes()
    backups = sorted(journal.backup_dir(jpath).glob("*.csv"))
    props = rh.propose(log, FIGHTS, FIGHTERS)
    assert (props.status == rh.MATCH).all()
    assert jpath.read_bytes() == before and sorted(journal.backup_dir(jpath).glob("*.csv")) == backups
    assert rh.write_confirmed([]) == (0, [])                       # nothing ticked
    assert jpath.read_bytes() == before

    # Tick only the first row: only it is written, after a backup.
    p = props.iloc[0]
    assert rh.write_confirmed([(p.row, p.fighter_a, p.fighter_b, p.proposed_winner)]) == (1, [])
    after = journal.load()
    assert after["actual_winner"].tolist() == ["Bea Beta", ""]
    assert len(list(journal.backup_dir(jpath).glob("*.csv"))) == len(backups) + 1


def test_write_refuses_stale_or_wrong_rows(jpath):
    make_journal([("Ann Alpha", "Bea Beta", "2030-01-10", "Ann Alpha"), ("Cat Gamma", "Dee Delta", "2030-01-10")])
    before = jpath.read_bytes()
    written, refused = rh.write_confirmed([(0, "Ann Alpha", "Bea Beta", "Bea Beta"),     # already has a result
                                           (1, "Cat Gamma", "Dee Delta", "Eve Eps"),     # not in the fight
                                           (7, "Ann Alpha", "Bea Beta", "Ann Alpha")])   # no such row
    assert written == 0 and len(refused) == 3 and jpath.read_bytes() == before


@pytest.mark.needs_data
def test_app_check_for_results_writes_nothing(jpath):
    """In the app, pressing "Check for results" shows proposals and leaves the file as it was."""
    from streamlit.testing.v1 import AppTest
    from src.features import load_processed
    fights, fighters = load_processed()
    names = fighters.set_index("fighter_id")["name"]
    last = fights[fights["date"] == fights["date"].max()].iloc[0]
    journal.add(names[last["r_id"]], names[last["b_id"]], last["date"].date(), 0.55, version="v1")
    before = jpath.read_bytes()

    at = AppTest.from_file("../app.py", default_timeout=180).run()
    next(b for b in at.button if b.label == "Check for results").click().run()
    assert not at.exception, at.exception
    write = next(b for b in at.button if b.label.startswith("Write ticked results"))
    assert write.label == "Write ticked results (0)" and write.disabled     # nothing ticked by default
    assert jpath.read_bytes() == before and not journal.backup_dir(jpath).exists()


@pytest.mark.needs_data
def test_app_writes_only_the_ticked_row_after_confirming(jpath):
    from streamlit.testing.v1 import AppTest
    from src.features import load_processed
    fights, fighters = load_processed()
    names = fighters.set_index("fighter_id")["name"]
    last = fights[fights["date"] == fights["date"].max()]
    for _, r in last.head(2).iterrows():
        journal.add(names[r["r_id"]], names[r["b_id"]], r["date"].date(), 0.55, version="v1")
    first = last.iloc[0]
    winner = names[first["winner_id"]] if pd.notna(first["winner_id"]) else journal.DRAW

    at = AppTest.from_file("../app.py", default_timeout=180).run()
    next(b for b in at.button if b.label == "Check for results").click().run()
    boxes = [c for c in at.checkbox if c.key and c.key.startswith("result_tick_")]
    assert len(boxes) == 2 and not any(c.value for c in boxes)         # all unticked by default
    boxes[0].check().run()
    assert journal.load()["actual_winner"].tolist() == ["", ""]        # ticking alone writes nothing
    next(b for b in at.button if b.label == "Write ticked results (1)").click().run()
    assert not at.exception, at.exception
    assert journal.load()["actual_winner"].tolist() == [winner, ""]
    assert any(s.value == "Wrote 1 result to the journal." for s in at.success)
