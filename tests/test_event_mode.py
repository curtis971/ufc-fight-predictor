"""Event mode on the Fight card tab: one card table, "Save all to journal" without
duplicates or unresolved names, and the Journal's pending count by event date.

Temporary journals only (UFC_JOURNAL_PATH); the real data/predictions.csv is never touched.
Run from the project folder:  python -m pytest tests/test_event_mode.py
"""

import datetime as dt

import pandas as pd
import pytest

from src import fight_card as fc
from src import journal
from src.features import load_processed

DAY = dt.date(2030, 1, 1)


@pytest.fixture
def jpath(tmp_path, monkeypatch):
    path = tmp_path / "predictions.csv"
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(path))
    return path


@pytest.fixture(scope="module")
def data():
    fights, fighters = load_processed()
    return fights, fighters, fights["date"].max()


def run_app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file("../app.py", default_timeout=180).run()


def paste(at, text, as_of=None):
    next(t for t in at.text_area if t.label == "Matchups, one per line").set_value(text).run()
    if as_of is not None:
        next(d for d in at.date_input if d.key == "card_as_of").set_value(as_of).run()
    return at


# ------------------------------------------------------------------ saving
def test_second_save_adds_no_duplicates_and_reports_exactly_what_happened(jpath):
    preds = [("Ann", "Bea", 0.7), ("Cat", "Dee", 0.4)]
    saved, skipped = journal.save_card(preds, DAY, version="v1")
    assert [(r["fighter_a"], r["fighter_b"], r["fight_date"]) for r in saved] == [
        ("Ann", "Bea", "2030-01-01"), ("Cat", "Dee", "2030-01-01")] and skipped == []
    saved, skipped = journal.save_card(preds + [("Bea", "Ann", 0.3)], DAY, version="v1")
    assert saved == [] and skipped == preds + [("Bea", "Ann", 0.3)]
    assert len(journal.load()) == 2


def test_an_empty_card_writes_nothing(jpath):
    assert journal.save_card([], DAY, version="v1") == ([], [])
    assert not jpath.exists() and not journal.backup_dir(jpath).exists()


def test_a_save_with_only_duplicates_does_not_rewrite_the_file(jpath):
    journal.save_card([("Ann", "Bea", 0.7)], DAY, version="v1")
    before = jpath.read_bytes()
    journal.save_card([("Ann", "Bea", 0.7)], DAY, version="v1")
    assert jpath.read_bytes() == before and not journal.backup_dir(jpath).exists()


# ------------------------------------------------------------------ pending
def test_pending_count_and_grouping_by_event_date():
    log = pd.DataFrame({
        "fighter_a": ["A", "C", "E", "G", "I"], "fighter_b": ["B", "D", "F", "H", "J"],
        "fight_date": ["2030-02-01", "2030-01-01", "2030-02-01", "2030-01-01", "2030-03-01"],
        "actual_winner": ["", "C", "", "", journal.DRAW]})
    assert len(journal.pending(log)) == 3
    g = journal.pending_by_date(log)
    assert g["Event date"].tolist() == ["2030-01-01", "2030-02-01"]
    assert g["Waiting"].tolist() == [1, 2]
    assert g["Fights"].tolist() == ["G vs H", "A vs B; E vs F"]


def test_pending_of_an_empty_journal():
    g = journal.pending_by_date(pd.DataFrame(columns=journal.COLUMNS))
    assert g.empty and list(g.columns) == ["Event date", "Waiting", "Fights"]


# ------------------------------------------------------------------ flags
def test_less_reliable_flag_says_why_in_either_corner_order():
    vet = pd.Series({"n_fights": 10, "days_since_last": 100})
    rookie = pd.Series({"n_fights": 1, "days_since_last": 100})
    away = pd.Series({"n_fights": 10, "days_since_last": 500})
    assert fc.reliability_note(vet, rookie) == fc.reliability_note(rookie, vet) == "little data"
    assert fc.reliability_note(away, vet) == "layoff over a year"
    assert fc.reliability_note(rookie, away) == "little data, layoff over a year"


# ------------------------------------------------------------------ app
@pytest.mark.needs_data
def test_app_unresolved_names_are_never_saved(jpath):
    at = paste(run_app(), "Zzqx Wvvy vs Qqqz Xxxy\nAlso Unknownperson vs Nobody Atall")
    assert not at.exception, at.exception
    assert not any(b.label == "Save all to journal" for b in at.button)
    assert not jpath.exists()


@pytest.mark.needs_data
def test_app_empty_card_shows_no_save_button_and_writes_nothing(jpath):
    at = run_app()
    assert not any(b.label == "Save all to journal" for b in at.button)
    paste(at, "   \n\n")
    assert not any(b.label == "Save all to journal" for b in at.button)
    assert not jpath.exists()


@pytest.mark.needs_data
def test_app_card_order_save_confirmation_and_pending_count(jpath, data):
    fights, fighters, as_of = data
    names = fighters.set_index("fighter_id")["name"]
    _, _, sample = fc.sample_card(fights, names)
    at = paste(run_app(), sample, as_of=as_of.date())
    assert not at.exception, at.exception
    table = next(d for d in at.dataframe if "Pick" in d.value.columns).value
    assert table["Fight #"].tolist() == [1, 2, 3, 4, 5]                   # card order as pasted
    assert list(table.columns) == fc.COLUMNS
    next(b for b in at.button if b.label == "Save all to journal").click().run()
    assert not at.exception, at.exception
    confirm = next(m.value for m in at.markdown if m.value.startswith("- Saved: "))
    assert confirm.count("- Saved: ") == 5
    log = journal.load()
    assert len(log) == 5 and set(log["fight_date"]) == {f"{dt.date.today():%Y-%m-%d}"}

    tab = at.tabs[3]
    waiting = next(m for m in tab.metric if m.label == "Waiting for a result")
    assert waiting.value == "5 of 5"
    groups = [e for e in tab.expander if e.label.startswith("Event date ")]
    assert [e.label for e in groups] == [f"Event date {dt.date.today():%Y-%m-%d}: 5 waiting"]
    assert groups[0].markdown[0].value.count("\n") == 4                  # 5 fights listed


# ------------------------------------------------------------------ compact view
def compact_input():
    return pd.DataFrame({
        "Fight #": [1, 2, 3], "Fighter A": ["Ann", "Cat", "Eve"], "Fighter B": ["Bea", "Dee", "Fay"],
        "A win chance": [0.3021, 0.505, 0.8], "B win chance": [0.6979, 0.495, 0.2],
        "Range (A / B)": ["28%–32% / 68%–72%", "", "78%–82% / 18%–22%"], "Pick": ["Bea", "Cat", "Eve"],
        "Confidence": ["strong", "coin flip", "strong"], "Goes the distance": [0.4, 0.5, 0.3],
        "Flags": ["less reliable (little data, layoff over a year), have met before", "", "different divisions"]})


def test_compact_table_merges_columns_and_keeps_the_meaning():
    t = fc.compact_table(compact_input())
    assert list(t.columns) == fc.COMPACT_COLUMNS
    assert t["Fight"].tolist() == ["Ann vs Bea", "Cat vs Dee", "Eve vs Fay"]
    assert t["A / B"].tolist() == ["30% / 70%", "50% / 50%", "80% / 20%"]      # always adds up to 100
    assert t["Likely range (A / B)"].tolist() == ["28–32 / 68–72", "", "78–82 / 18–22"]
    assert t["Flags"].tolist() == ["little data, layoff over a year, have met before", "", "different divisions"]
    assert t["#"].tolist() == [1, 2, 3] and t["Tier"].tolist() == ["strong", "coin flip", "strong"]


@pytest.mark.needs_data
def test_app_shows_the_compact_view_and_keeps_every_column_behind_the_expander(jpath, data):
    fights, fighters, as_of = data
    _, _, sample = fc.sample_card(fights, fighters.set_index("fighter_id")["name"])
    at = paste(run_app(), sample, as_of=as_of.date())
    compact = next(d.value for d in at.tabs[1].dataframe if "A / B" in d.value.columns)
    full = next(d.value for d in at.tabs[1].dataframe if "Pick" in d.value.columns)
    assert list(compact.columns) == fc.COMPACT_COLUMNS and list(full.columns) == fc.COLUMNS
    assert compact["#"].tolist() == full["Fight #"].tolist()
    assert any(e.label == "Show all columns" for e in at.tabs[1].expander)
