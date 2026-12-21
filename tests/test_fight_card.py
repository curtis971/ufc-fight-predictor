"""Tests for the Fight card tab (src/fight_card.py, journal.add_many). Temporary files only."""

import datetime as dt
import io

import pandas as pd
import pytest

from src import fight_card as fc
from src import journal
from src.features import load_processed
from src.method import load_method_model
from src.predict import load_model


# ------------------------------------------------------------------ parsing
@pytest.mark.parametrize("line", [
    "Ann Lee vs Bea Kim", "Ann Lee vs. Bea Kim", "Ann Lee v Bea Kim", "Ann Lee v. Bea Kim",
    "Ann Lee VS Bea Kim", "  Ann   Lee   vs.   Bea  Kim  ",
])
def test_parse_formats(line):
    [parsed] = fc.parse_card(line)
    assert (parsed.a, parsed.b, parsed.error) == ("Ann Lee", "Bea Kim", None)


def test_parse_skips_blank_lines_and_flags_bad_ones():
    lines = fc.parse_card("Ann vs Bea\n\n   \nAnn and Bea\nvs Bea\nAnn vs Bea vs Cat\nVasquez v Vovk")
    assert [l.number for l in lines] == [1, 4, 5, 6, 7]
    assert [l.error is None for l in lines] == [True, False, False, False, True]
    assert (lines[-1].a, lines[-1].b) == ("Vasquez", "Vovk")  # a "v" inside a name isn't a separator


def test_parse_empty():
    assert fc.parse_card("") == [] and fc.parse_card(None) == []


# ------------------------------------------------------------------ name matching
@pytest.fixture
def index():
    return fc.NameIndex(pd.DataFrame({
        "fighter_id": ["j1", "s1", "s2", "m1"],
        "name": ["José Aldo", "Bruno Silva", "Bruno Silva", "Mateusz Gamrot"]}))


def test_normalize_name():
    assert fc.normalize_name("  JOSÉ   aldo ") == "jose aldo"
    assert fc.normalize_name("Zabit Magomedsharipov") == "zabit magomedsharipov"


@pytest.mark.parametrize("query", ["José Aldo", "jose aldo", "JOSE   ALDO ", "Jôsé Àldo"])
def test_match_ignores_case_accents_and_spaces(index, query):
    m = index.match(query)
    assert (m.status, m.fighter_id) == ("matched", "j1")


def test_ambiguous_name_is_not_guessed(index):
    m = index.match("bruno silva")
    assert m.status == "ambiguous" and m.fighter_id is None
    assert m.suggestions == ["s1", "s2"]


def test_unknown_name_gets_suggestions_not_a_guess(index):
    m = index.match("Mateus Gamrott")
    assert m.status == "not_found" and m.fighter_id is None
    assert m.suggestions[0] == "m1"
    m = index.match("Gamrot")                 # surname only: suggested, not matched
    assert (m.status, m.suggestions) == ("not_found", ["m1"])
    assert index.match("Nobody Atall").suggestions == []


# ------------------------------------------------------------------ predictions on real data
@pytest.fixture(scope="module")
def real():
    fights, fighters = load_processed()
    as_of = fights["date"].max()            # the latest event: its own fights aren't included
    people = fc.roster(fights, fighters, as_of).reset_index().set_index("fighter_id")
    return load_model(), fights, fighters, people, as_of


def test_confidence_labels():
    assert [fc.confidence(p) for p in (0.5, 0.5499, 0.55, 0.65, 0.6501, 0.9)] == \
        ["coin flip", "coin flip", "lean", "lean", "strong", "strong"]


@pytest.mark.needs_data
def test_listing_order_flips_probabilities_exactly(real):
    bundle, fights, _, people, as_of = real
    ids = list(people.index[:40])
    for a_id, b_id in zip(ids[::2], ids[1::2]):
        ab = fc.predict_fight(bundle, people, fights, a_id, b_id, as_of)
        ba = fc.predict_fight(bundle, people, fights, b_id, a_id, as_of)
        assert (ab["A win chance"], ab["B win chance"]) == (ba["B win chance"], ba["A win chance"])
        assert ab["Pick"] == ba["Pick"] or ab["A win chance"] == ab["B win chance"]
        assert (ab["Confidence"], ab["Flags"]) == (ba["Confidence"], ba["Flags"])


@pytest.mark.needs_data
def test_sample_card_is_real_and_fully_predictable(real):
    bundle, fights, fighters, people, as_of = real
    names = fighters.set_index("fighter_id")["name"]
    event, date, text = fc.sample_card(fights, names)
    lines = fc.parse_card(text)
    assert len(lines) == 5 and date == fights["date"].max()
    index = fc.NameIndex(fighters)
    night = fights[fights["date"] == date]
    before = fights[fights["date"] < fc.example_as_of(date)]
    example_people = set(before["r_id"]) | set(before["b_id"])
    real_pairs = {frozenset(p) for p in zip(night["r_id"], night["b_id"])}
    for line in lines:
        a, b = index.match(line.a), index.match(line.b)
        assert a.status == b.status == "matched", line.text
        assert frozenset((a.fighter_id, b.fighter_id)) in real_pairs
        assert {a.fighter_id, b.fighter_id} <= set(people.index)
        assert {a.fighter_id, b.fighter_id} <= example_people     # as dated by "Use this example"


def _night(date, pairs, event="UFC 1: Ann vs. Bea", title=()):
    return pd.DataFrame({"date": pd.Timestamp(date), "event_id": "e" + date, "event_name": event,
                         "r_id": [r for r, _ in pairs], "b_id": [b for _, b in pairs],
                         "title_fight": [int(i in title) for i in range(len(pairs))]})


SAMPLE_NAMES = pd.Series({k: f"{k} {k}son" for k in "ABCDEFGHIJKLMN"} | {"A": "Ann Ann", "B": "Bea Bea"})


def test_sample_card_skips_debuts_and_keeps_the_headliner_first():
    """Only fights where both fighters have a UFC fight before the example's "Stats as
    of" date (the day before the event); headliner first, then card order."""
    earlier = _night("2030-01-01", [("A", "C"), ("B", "D"), ("E", "F"), ("G", "H"), ("I", "J"), ("K", "L")])
    last = _night("2030-03-01", [("E", "F"), ("G", "M"), ("A", "B"), ("C", "D"), ("I", "N"), ("K", "L"),
                                 ("H", "J")])                    # M and N debut on this night
    event, date, text = fc.sample_card(pd.concat([earlier, last]), SAMPLE_NAMES)
    assert (event, date) == ("UFC 1: Ann vs. Bea", pd.Timestamp("2030-03-01"))
    assert text.splitlines() == ["Ann Ann vs Bea Bea", "E Eson vs F Fson", "C Cson vs D Dson",
                                 "K Kson vs L Lson", "H Hson vs J Json"]
    assert fc.example_as_of(date) == pd.Timestamp("2030-02-28")


def test_sample_card_uses_fewer_fights_when_fewer_qualify():
    earlier = _night("2030-01-01", [("A", "C"), ("B", "D")])
    last = _night("2030-03-01", [("A", "M"), ("C", "D"), ("N", "B"), ("A", "B")])
    assert fc.sample_card(pd.concat([earlier, last]), SAMPLE_NAMES)[2].splitlines() == [
        "Ann Ann vs Bea Bea", "C Cson vs D Dson"]
    # A fight the day before the event is after "Stats as of": it doesn't count either.
    eve = _night("2030-02-28", [("M", "N")])
    debut_only = _night("2030-03-01", [("M", "N")])
    assert fc.sample_card(pd.concat([earlier, eve, debut_only]), SAMPLE_NAMES)[2] == ""


@pytest.mark.needs_data
def test_flags(real):
    bundle, fights, _, people, as_of = real
    p = people
    veteran = (p["n_fights"] >= 3) & (p["days_since_last"] <= 365)
    # Less reliable: a fighter with fewer than 3 fights vs a busy veteran.
    rookie = p.index[p["n_fights"] < 3][0]
    vet_same = p.index[veteran & (p["division"] == p.at[rookie, "division"])][0]
    assert "less reliable" in fc.predict_fight(bundle, p, fights, rookie, vet_same, as_of)["Flags"]
    # Different divisions, between two active veterans who never met.
    lw = p.index[veteran & (p["division"] == "Lightweight")]
    hw = p.index[veteran & (p["division"] == "Heavyweight")]
    row = fc.predict_fight(bundle, p, fights, lw[0], hw[0], as_of)
    assert row["Flags"] == "different divisions"
    row = fc.predict_fight(bundle, p, fights, lw[0], lw[1], as_of)
    assert "different divisions" not in row["Flags"]
    # Have met before: a rematch from the data, as of a date after their first fight.
    pair = fights.groupby([fights[["r_id", "b_id"]].min(axis=1), fights[["r_id", "b_id"]].max(axis=1)]).size()
    a_id, b_id = pair[pair >= 2].index[-1]
    met = fights[((fights.r_id == a_id) & (fights.b_id == b_id)) | ((fights.r_id == b_id) & (fights.b_id == a_id))]
    first, second = met["date"].min(), met["date"].max()
    for when, expected in ((first, False), (second, True)):
        ppl = fc.roster(fights, load_processed()[1], when).reset_index().set_index("fighter_id")
        if expected or (a_id in ppl.index and b_id in ppl.index):  # both have fought by the rematch
            assert ("have met before" in fc.predict_fight(bundle, ppl, fights, a_id, b_id, when)["Flags"]) == expected


@pytest.mark.needs_data
def test_table_sorting_and_csv_round_trip(real):
    bundle, fights, _, people, as_of = real
    ids = list(people.index[100:112])
    method_bundle = load_method_model()
    rows = [fc.predict_fight(bundle, people, fights, a, b, as_of, number=i, method_bundle=method_bundle)
            for i, (a, b) in enumerate(zip(ids[::2], ids[1::2]), start=1)]
    assert all(0 < r["Goes the distance"] < 1 for r in rows)
    table = fc.card_table(rows)
    assert list(table.columns) == fc.COLUMNS
    best = table[["A win chance", "B win chance"]].max(axis=1)
    assert best.is_monotonic_decreasing
    assert list(fc.card_table(rows, keep_card_order=True)["Fight #"]) == list(range(1, 7))
    back = pd.read_csv(io.StringIO(fc.to_csv(table)), keep_default_na=False)
    pd.testing.assert_frame_equal(back, table, check_dtype=False)


@pytest.mark.needs_data
def test_resolve_card_statuses(real):
    """Debuts (no UFC fights before "Stats as of") are left out without crashing; unmatched
    names wait for a pick; picks and skips are honoured; the rest is ready to predict."""
    bundle, fights, fighters, people, as_of = real
    names = fighters.set_index("fighter_id")["name"]
    index = fc.NameIndex(fighters)
    night = fights[fights["date"] == as_of]
    debuts = [f for f in pd.concat([night.r_id, night.b_id]) if f not in people.index
              and len(index.by_norm[fc.normalize_name(names[f])]) == 1]
    assert debuts, "expected at least one debut on the latest card"
    vets = [f for f in people.index if len(index.by_norm[fc.normalize_name(names[f])]) == 1][:4]
    silva = sorted(fighters.loc[fighters["name"] == "Bruno Silva", "fighter_id"])
    text = "\n".join([
        f"{names[vets[0]]} vs {names[vets[1]]}",          # 1 ready
        f"{names[debuts[0]]} vs {names[vets[2]]}",        # 2 no UFC history
        f"Bruno Silva vs {names[vets[3]]}",               # 3 ambiguous
        f"{names[vets[0]].upper()}x vs {names[vets[1]]}",  # 4 not found -> skipped
        "just some text",                                 # 5 unreadable
    ])
    lines = fc.parse_card(text)
    waiting = fc.unresolved_names(lines, index)
    assert [(l.number, side, m.status) for l, side, _, m in waiting] == \
        [(3, "A", "ambiguous"), (4, "A", "not_found")]
    assert waiting[0][3].suggestions == silva

    ready, problems = fc.resolve_card(lines, index, people)
    assert ready == [(1, vets[0], vets[1])]
    status = {p["Line"]: p["Status"] for p in problems}
    assert status[2] == f"no UFC history ({names[debuts[0]]})"
    assert status[3] == status[4] == "needs attention"
    assert status[5].startswith("can't read this line")

    picked = next(f for f in silva if f in people.index)
    ready, problems = fc.resolve_card(lines, index, people, {(3, "A"): picked, (4, "A"): fc.SKIP})
    assert ready == [(1, vets[0], vets[1]), (3, picked, vets[3])]
    assert {p["Line"]: p["Status"] for p in problems}[4] == "skipped"
    rows = [fc.predict_fight(bundle, people, fights, a, b, as_of, number=n) for n, a, b in ready]
    assert len(fc.card_table(rows)) == 2


# ------------------------------------------------------------------ journal
def test_save_all_twice_does_not_duplicate(tmp_path):
    path = tmp_path / "p.csv"
    day = dt.date(2030, 1, 1)
    preds = [("Ann", "Bea", 0.7), ("Cat", "Dee", 0.4)]
    assert journal.add_many(preds, day, version="v1", path=path) == (2, 0)
    assert journal.add_many(preds, day, version="v1", path=path) == (0, 2)
    # Same fighters in the other corner order: still a duplicate.
    assert journal.add_many([("Bea", "Ann", 0.3)], day, version="v1", path=path) == (0, 1)
    # A different fight date or model version is a new prediction; repeats in one batch are skipped.
    assert journal.add_many([("Ann", "Bea", 0.7), ("Ann", "Bea", 0.7)], dt.date(2030, 2, 1),
                            version="v1", path=path) == (1, 1)
    assert journal.add_many([("Ann", "Bea", 0.7)], day, version="v2", path=path) == (1, 0)
    log = journal.load(path)
    assert len(log) == 4
    assert log.loc[0, ["fighter_a", "fighter_b", "fight_date", "p_a", "p_b"]].tolist() == \
        ["Ann", "Bea", "2030-01-01", 0.7, pytest.approx(0.3)]


# ------------------------------------------------------------------ app
@pytest.mark.slow
@pytest.mark.needs_data
def test_app_fight_card_tab(tmp_path, monkeypatch, real):
    """Paste a card with an unknown and a no-history name, resolve it, predict, save twice."""
    from streamlit.testing.v1 import AppTest

    _, fights, fighters, _, as_of = real
    path = tmp_path / "predictions.csv"
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(path))
    names = fighters.set_index("fighter_id")["name"]
    _, _, sample = fc.sample_card(fights, names)
    # Line 6 repeats the latest card's line 1 with fighter A misspelled (last letter
    # doubled, like "Gamrot" -> "Gamrott"), so it needs a pick and is then a duplicate.
    a_name, b_name = sample.splitlines()[0].split(" vs ")
    typo = a_name + a_name[-1]
    latest = fights[fights["date"] == as_of]
    a_id = names[names.index.isin(set(latest["r_id"]) | set(latest["b_id"])) & names.eq(a_name)].index.item()

    at = AppTest.from_file("../app.py", default_timeout=180).run()
    box = next(t for t in at.text_area if t.label == "Matchups, one per line")
    box.set_value(sample + f"\n{typo} vs {b_name}\nnot a matchup").run()
    next(d for d in at.date_input if d.label == "Stats as of" and d.key == "card_as_of").set_value(
        as_of.date()).run()
    assert not at.exception, at.exception
    assert any(w.value == "Some names need attention: pick the right fighter in each box above, "
               "or delete that line to skip the fight. Predictions run once every name is settled."
               for w in at.warning)
    pick = next(s for s in at.selectbox if s.label.startswith(f'Line 6, "{typo}"'))
    assert pick.options[1].startswith(f"{a_name}  ·  ")
    pick.set_value(a_id).run()
    assert not at.exception, at.exception
    assert not any("need attention" in w.value for w in at.warning)

    # Lines 1-5 (the sample) and line 6 (a repeat of line 1) are predicted; line 7 isn't.
    table = next(d for d in at.dataframe if "Pick" in d.value.columns).value
    assert sorted(table["Fight #"]) == [1, 2, 3, 4, 5, 6] and list(table.columns) == fc.COLUMNS
    assert table["Goes the distance"].between(0, 1, inclusive="neither").all()
    statuses = next(d for d in at.dataframe if "Status" in d.value.columns).value
    assert statuses["Line"].tolist() == [7] and "can't read this line" in statuses["Status"].iloc[0]

    next(b for b in at.button if b.label == "Save all to journal").click().run()
    assert [s.value for s in at.success if "Journal" in s.value] == [
        "Saved 5 predictions to the Journal; skipped 1 as duplicate "
        "(same two fighters, fight date and model version)."]
    next(b for b in at.button if b.label == "Save all to journal").click().run()
    assert any(s.value.startswith("Saved 0 predictions to the Journal; skipped 6") for s in at.success)
    assert len(journal.load(path)) == 5
