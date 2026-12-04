"""Journal safety: backups, download, read-only integrity check.
Temporary paths only (UFC_JOURNAL_PATH); the real data/predictions.csv is never touched.

Run from the project folder:  python -m pytest tests/test_journal_safety.py
"""

import datetime as dt

import pandas as pd
import pytest

from src import journal


@pytest.fixture
def jpath(tmp_path, monkeypatch):
    path = tmp_path / "data" / "predictions.csv"
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(path))
    return path


def test_first_write_has_nothing_to_back_up(jpath):
    journal.add("Ann", "Bea", dt.date(2026, 1, 10), 0.6, version="v1")
    assert jpath.exists() and not journal.backup_dir(jpath).exists()


def test_every_write_backs_up_the_previous_version(jpath):
    journal.add("Ann", "Bea", dt.date(2026, 1, 10), 0.6, version="v1")
    first = jpath.read_bytes()
    journal.add("Cat", "Dee", dt.date(2026, 1, 10), 0.4, version="v1")
    backups = sorted(journal.backup_dir(jpath).glob("predictions_*.csv"))
    assert len(backups) == 1 and backups[0].read_bytes() == first
    journal.set_result(0, "Ann")
    backups = sorted(journal.backup_dir(jpath).glob("predictions_*.csv"))
    assert len(backups) == 2 and len(journal.load(backups[-1])) == 2       # the 2-row version
    assert journal.backup_dir(jpath) == jpath.parent / "journal_backups"


def test_only_the_newest_30_backups_are_kept(jpath):
    journal.add("Ann", "Bea", dt.date(2026, 1, 10), 0.6, version="v1")
    made = []
    for i in range(35):
        journal.add(f"F{i}", f"G{i}", dt.date(2026, 1, 10), 0.5, version="v1")
        made.append(sorted(journal.backup_dir(jpath).glob("*.csv"))[-1].name)
    kept = sorted(p.name for p in journal.backup_dir(jpath).glob("*.csv"))
    assert len(kept) == journal.KEEP_BACKUPS == 30
    assert kept == sorted(made)[-30:]                                         # the newest ones
    assert len(journal.load(journal.backup_dir(jpath) / kept[-1])) == 35     # the version before the last write


def corrupt() -> pd.DataFrame:
    return pd.DataFrame([
        {"saved_at": "t", "fighter_a": "Ann", "fighter_b": "Bea", "fight_date": "2026-01-10",
         "p_a": 0.6, "p_b": 0.4, "model_version": "v1", "actual_winner": "Ann"},
        {"saved_at": "t", "fighter_a": "Bea", "fighter_b": "Ann", "fight_date": "2026-01-10",
         "p_a": 0.4, "p_b": 0.6, "model_version": "v1", "actual_winner": ""},          # duplicate of row 0
        {"saved_at": "t", "fighter_a": "Cat", "fighter_b": "Dee", "fight_date": "2026-01-10",
         "p_a": 1.4, "p_b": -0.4, "model_version": "v1", "actual_winner": "Cat"},       # impossible chances
        {"saved_at": "t", "fighter_a": "Eve", "fighter_b": "Fay", "fight_date": "2026-01-10",
         "p_a": 0.5, "p_b": 0.5, "model_version": "v1", "actual_winner": "Gus"},        # winner not in fight
    ], columns=journal.COLUMNS)


def test_integrity_check_finds_each_problem():
    p = journal.integrity_problems(corrupt())
    text = p.groupby("row")["problem"].apply(" | ".join)
    assert "duplicate of row 0" in text[1]
    assert "p_a = 1.4" in text[2] and "p_b = -0.4" in text[2]
    assert "winner 'Gus' is neither fighter" in text[3]
    assert 0 not in text.index
    assert journal.integrity_problems(corrupt().iloc[[0, 3]].assign(actual_winner=["Ann", "Fay"])).empty


def test_non_numeric_chance_is_reported():
    df = corrupt().iloc[[0]].astype({"p_a": object})
    df.loc[0, "p_a"] = "sixty"
    assert "p_a = 'sixty'" in journal.integrity_problems(df)["problem"].iloc[0]


@pytest.mark.needs_data
def test_app_warns_about_a_corrupt_journal_and_never_changes_it(jpath):
    from streamlit.testing.v1 import AppTest
    jpath.parent.mkdir(parents=True)
    corrupt().to_csv(jpath, index=False)
    before = jpath.read_bytes()
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    assert not at.exception, at.exception
    tab = at.tabs[3]
    warning = " ".join(w.value for w in tab.warning)
    assert "looks wrong" in warning or "look wrong" in warning
    assert "Row 1" in warning and "Row 2" in warning and "Row 3" in warning
    assert jpath.read_bytes() == before                          # nothing fixed or deleted
    assert not journal.backup_dir(jpath).exists()                # and nothing written at all


def test_download_content_equals_the_file(jpath):
    journal.add("Ann", "Bea", dt.date(2026, 1, 10), 0.6, version="v1")
    assert journal.export_bytes(jpath) == jpath.read_bytes()
    assert journal.export_bytes(jpath.parent / "missing.csv") == b""


@pytest.mark.needs_data
def test_app_offers_the_download_and_says_where_backups_live(jpath):
    from streamlit.testing.v1 import AppTest
    journal.add("Ann", "Bea", dt.date(2026, 1, 10), 0.6, version="v1")
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    assert not at.exception, at.exception
    tab = at.tabs[3]
    assert any("journal_backups" in c.value for c in tab.caption)
    buttons = [e for e in tab.get("download_button")]
    assert len(buttons) == 1
