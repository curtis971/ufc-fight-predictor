"""Fight card: the Example card dated like a real pre-fight prediction (1a), and fighters
with no UFC fight yet recognised as debuts instead of unknown names (1b).

Unit tests use small hand-made tables; the app tests use the real data (needs_data).
"""

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from src import fight_card as fc
from src import pro_records as pr

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ 1b, unit
@pytest.fixture
def index():
    fighters = pd.DataFrame({"fighter_id": ["a1", "b1"], "name": ["Ann Lee", "Bea Kim"]})
    # "Ann Lee" is also in the raw list: having UFC fights wins, she stays "matched".
    return fc.NameIndex(fighters, no_ufc_fights=["Cara Debut", "Ann Lee", "José Novo", None, ""])


def test_match_statuses(index):
    assert index.match("Ann Lee").status == "matched"
    assert index.match("cara  DEBUT").status == "debut"
    assert index.match("Jose Novo").status == "debut"               # accents and case ignored
    assert index.match("Zed Unknown").status == "not_found"
    assert fc.NameIndex(index.names.reset_index()).match("Cara Debut").status == "not_found"   # no raw list


def test_debut_line_is_reported_not_flagged_and_needs_no_pick(index):
    lines = fc.parse_card("Ann Lee vs Bea Kim\nCara Debut vs Bea Kim\nZed Unknown vs Ann Lee\n"
                          "Cara Debut vs Zed Typo")
    people = pd.DataFrame(index=["a1", "b1"])
    ready, problems = fc.resolve_card(lines, index, people)
    assert ready == [(1, "a1", "b1")]
    status = {p["Line"]: p["Status"] for p in problems}
    assert status[2] == f"{fc.UFC_DEBUT} (Cara Debut)"
    assert status[3] == fc.NEEDS_ATTENTION                          # a really unknown name still asks
    assert status[4] == f"{fc.UFC_DEBUT} (Cara Debut)"              # never predicted, so no pick needed
    assert [(l.number, side) for l, side, _, _ in fc.unresolved_names(lines, index)] == [(3, "A")]
    assert fc.debut_names(lines[1], index) == ["Cara Debut"]


def test_debut_sentence():
    assert fc.debut_sentence("Cara Debut") == ("Cara Debut is making a UFC debut (or has no UFC fight in "
                                               "our data), so there's no prediction.")


def test_raw_fighter_names(tmp_path):
    assert fc.raw_fighter_names(tmp_path / "missing.csv") == []
    (tmp_path / "bad.csv").write_text("id,other\n1,x\n", encoding="utf-8")
    assert fc.raw_fighter_names(tmp_path / "bad.csv") == []
    (tmp_path / "fighter.csv").write_text("fighter_id,fighter_name\n1,Cara Debut\n2,\n", encoding="utf-8")
    assert fc.raw_fighter_names(tmp_path / "fighter.csv") == ["Cara Debut"]


def test_debut_fighter_still_gets_the_before_the_ufc_panel(index, tmp_path):
    fights = pd.DataFrame({"date": pd.to_datetime([]), "r_id": [], "b_id": []})
    got = pr.card_fighters(fc.parse_card("Cara Debut vs Bea Kim"), index, {}, fights, dt.date(2026, 12, 5))
    assert [(g["name"], g["in_data"], g.get("debut")) for g in got] == [
        ("Cara Debut", False, True), ("Bea Kim", True, None)]
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "cara-debut.json").write_text('{"data": []}', encoding="utf-8")
    assert pr.panel(got[0], dt.date(2026, 12, 5), raw)["title"].endswith("(no UFC fight in our data)")


# ------------------------------------------------------------------ the app, on real data
def card_app(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "journal.csv"))
    monkeypatch.setenv("UFC_PRO_HISTORY_DIR", str(tmp_path / "no-cache"))
    return AppTest.from_file("../app.py", default_timeout=180).run()


def box(at):
    return next(t for t in at.text_area if t.label == "Matchups, one per line")


def as_of(at):
    return next(d for d in at.date_input if d.key == "card_as_of")


def table(at):
    return next(d for d in at.dataframe if "Pick" in d.value.columns).value


@pytest.fixture(scope="module")
def real():
    from src.features import load_processed
    fights, fighters = load_processed()
    names = fighters.set_index("fighter_id")["name"]
    event, event_date, sample = fc.sample_card(fights, names)
    return fights, fighters, names, event_date, sample


@pytest.mark.needs_data
@pytest.mark.slow
def test_example_is_dated_the_day_before_the_event(monkeypatch, tmp_path, real):
    from src.predict import load_model
    fights, fighters, names, event_date, sample = real
    at = card_app(monkeypatch, tmp_path)
    assert as_of(at).value == dt.date.today()                        # a pasted card: today, as before
    next(b for b in at.button if b.label == "Use this example").click().run()
    assert not at.exception, at.exception
    day_before = (event_date - pd.Timedelta(days=1)).date()
    assert box(at).value == sample and as_of(at).value == day_before
    assert next(d for d in at.date_input if d.key == "card_fight_date").value == event_date.date()

    # The table is exactly a pre-fight prediction: the same as predicting the card directly
    # with stats as of the day before, so the event's own fights aren't counted.
    shown = table(at)
    people = fc.roster(fights, fighters, day_before).reset_index().set_index("fighter_id")
    index = fc.NameIndex(fighters)
    ready, _ = fc.resolve_card(fc.parse_card(sample), index, people)
    rows = [fc.predict_fight(load_model(), people, fights, a, b, day_before, number=n) for n, a, b in ready]
    direct = fc.card_table(rows, keep_card_order=True)
    assert shown["A win chance"].tolist() == direct["A win chance"].tolist()
    assert shown["Flags"].tolist() == direct["Flags"].tolist()

    # Editing the box away from the example puts today's dates back.
    box(at).set_value(sample + "\nAnn Nobody vs Bea Nobody").run()
    assert as_of(at).value == dt.date.today()


def debut_name(fighters) -> str:
    """A fighter in the raw list with no UFC fight in the cleaned data, and a unique name."""
    raw = fc.raw_fighter_names(ROOT / "data" / "raw" / "fighter.csv")
    known = {fc.normalize_name(n) for n in fighters["name"]}
    counts = pd.Series([fc.normalize_name(n) for n in raw]).value_counts()
    return next(n for n in raw if fc.normalize_name(n) not in known and counts[fc.normalize_name(n)] == 1)


@pytest.mark.needs_data
@pytest.mark.slow
def test_debut_line_says_so_and_other_predictions_are_identical(monkeypatch, tmp_path, real):
    fights, fighters, names, event_date, sample = real
    newcomer = debut_name(fighters)
    other = sample.splitlines()[0].split(" vs ")[1]

    at = card_app(monkeypatch, tmp_path)
    as_of(at).set_value(event_date.date()).run()
    box(at).set_value(sample).run()
    before = table(at)

    box(at).set_value(sample + f"\n{newcomer} vs {other}\nZed Nobodyovich vs {other}").run()
    assert not at.exception, at.exception
    assert any(i.value == fc.debut_sentence(newcomer) for i in at.info)
    statuses = next(d for d in at.dataframe if "Status" in d.value.columns).value
    assert statuses.set_index("Line").loc[6, "Status"] == f"{fc.UFC_DEBUT} ({newcomer})"
    # The debut line needs no pick; the unknown name on line 7 still does.
    labels = [s.label for s in at.selectbox if s.label.startswith("Line ")]
    assert not any(newcomer in lab for lab in labels)
    assert any(lab.startswith('Line 7, "Zed Nobodyovich"') for lab in labels)

    # Skip line 7: the predictions for the other fights are exactly the same as before.
    next(s for s in at.selectbox if s.label.startswith('Line 7, "Zed Nobodyovich"')).set_value(fc.SKIP).run()
    assert not any("need attention" in w.value for w in at.warning)
    pd.testing.assert_frame_equal(table(at), before)
