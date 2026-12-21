"""Tests for the prediction journal (src/journal.py). Uses temporary files only."""

import datetime as dt
import math

import pandas as pd
import pytest

from src import journal


def test_empty_journal(tmp_path):
    path = tmp_path / "predictions.csv"
    log = journal.load(path)                 # file doesn't exist yet
    assert log.empty and list(log.columns) == journal.COLUMNS
    assert journal.score(log) == {"finished": 0, "accuracy": None, "log_loss": None}
    path.write_text("")                      # empty file
    assert journal.load(path).empty


def test_no_finished_fights_scores_nothing(tmp_path):
    path = tmp_path / "p.csv"
    journal.add("Ann", "Bea", dt.date(2030, 1, 1), 0.7, version="test", path=path)
    assert journal.score(journal.load(path))["finished"] == 0


def test_save_and_score(tmp_path):
    path = tmp_path / "p.csv"
    journal.add("Ann", "Bea", dt.date(2026, 1, 1), 0.8, version="test", path=path)   # Ann wins: right
    journal.add("Cat", "Dee", dt.date(2026, 1, 2), 0.6, version="test", path=path)   # Dee wins: wrong
    journal.add("Eve", "Fay", dt.date(2026, 1, 3), 0.3, version="test", path=path)   # Fay wins: right
    journal.add("Gia", "Hal", dt.date(2026, 1, 4), 0.5, version="test", path=path)   # draw: not scored
    journal.add("Ivy", "Jo", dt.date(2026, 1, 5), 0.9, version="test", path=path)    # not decided
    for i, w in enumerate(["Ann", "Dee", "Fay", journal.DRAW]):
        journal.set_result(i, w, path=path)

    log = journal.load(path)
    assert len(log) == 5
    assert log.loc[0, ["fighter_a", "p_a", "p_b", "model_version", "fight_date"]].tolist() == \
        ["Ann", 0.8, pytest.approx(0.2), "test", "2026-01-01"]
    assert log.loc[4, "actual_winner"] == ""

    s = journal.score(log)
    assert s["finished"] == 3
    assert s["accuracy"] == pytest.approx(2 / 3)
    assert s["log_loss"] == pytest.approx(-(math.log(0.8) + math.log(0.4) + math.log(0.7)) / 3)


def test_result_must_be_a_fighter_in_the_bout(tmp_path):
    path = tmp_path / "p.csv"
    journal.add("Ann", "Bea", dt.date(2026, 1, 1), 0.8, version="test", path=path)
    with pytest.raises(ValueError):
        journal.set_result(0, "Someone else", path=path)


def test_confident_wrong_pick_is_finite():
    log = pd.DataFrame([{"fighter_a": "A", "fighter_b": "B", "p_a": 1.0, "actual_winner": "B"}])
    assert math.isfinite(journal.score(log)["log_loss"])


def test_already_saved_says_what_save_card_will_skip_and_writes_nothing(tmp_path):
    path = tmp_path / "p.csv"
    day = dt.date(2030, 1, 1)
    journal.save_card([("Ann", "Bea", 0.7)], day, version="v1", path=path)
    before = path.read_bytes()
    preds = [("Bea", "Ann", 0.3), ("Cat", "Dee", 0.4), ("Cat", "Dee", 0.4), ("Eve", "Fay", 0.5)]
    flags = journal.already_saved(preds, day, version="v1", path=path)
    assert flags == [True, False, True, False]          # other corner order and a repeat count too
    assert path.read_bytes() == before and not (tmp_path / "journal_backups").exists()
    saved, skipped = journal.save_card(preds, day, version="v1", path=path)
    assert [(r["fighter_a"], r["fighter_b"]) for r in saved] == [p[:2] for p, d in zip(preds, flags) if not d]
    assert skipped == [p for p, d in zip(preds, flags) if d]
    assert journal.already_saved([("Ann", "Bea", 0.7)], day, version="v2", path=path) == [False]
