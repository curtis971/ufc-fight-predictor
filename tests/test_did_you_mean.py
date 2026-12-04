"""'Did you mean?' fighter search (fight_card.did_you_mean and the app).
Synthetic names for the matching; the app tests use a temporary journal path.

Run from the project folder:  python -m pytest tests/test_did_you_mean.py
"""

import pandas as pd
import pytest

from src import fight_card as fc


@pytest.fixture
def index():
    names = ["José Aldo", "Kayla Harrison", "Mateusz Gamrot", "Bruno Silva", "Bruno Silva",
             "Jean Silva", "Erick Silva", "Wanderlei Silva", "Anderson Silva", "Thiago Silva",
             "Glover Teixeira", "Jiří Procházka", "Alexander Volkanovski"]
    return fc.NameIndex(pd.DataFrame({"fighter_id": [f"id{i}" for i in range(len(names))], "name": names}))


def name(index, fid):
    return index.names[fid]


@pytest.mark.parametrize("typed, expected", [
    ("Kayla Harisson", "Kayla Harrison"),               # typo
    ("Mateus Gamrott", "Mateusz Gamrot"),               # two typos
    ("Alexander Volkanovsky", "Alexander Volkanovski"),
    ("Jiri Prochazka", "Jiří Procházka"),               # missing accents: an exact match
    ("Jose Aldo", "José Aldo"),
    ("Harrison Kayla", "Kayla Harrison"),               # swapped first and last name
    ("Silva Anderson", "Anderson Silva"),               # swapped, behind a very common surname
    ("Teixeira Glover", "Glover Teixeira"),
])
def test_the_right_fighter_is_suggested_first(index, typed, expected):
    ids = fc.did_you_mean(index, typed)
    assert 1 <= len(ids) <= 3
    assert name(index, ids[0]) == expected


def test_a_shared_name_offers_each_fighter_never_one(index):
    ids = fc.did_you_mean(index, "bruno silva")
    assert [name(index, f) for f in ids] == ["Bruno Silva", "Bruno Silva"]


def test_no_close_match_gives_nothing_and_no_error(index):
    assert fc.did_you_mean(index, "Zzyzx Qwerty") == []
    assert fc.did_you_mean(index, "   ") == []


def test_at_most_three_suggestions(index):
    assert len(fc.did_you_mean(index, "Silva")) == 3


def test_name_similarity_ignores_word_order():
    assert fc.name_similarity("gamrot mateusz", "mateusz gamrot") == 1.0
    assert fc.name_similarity("a b", "c d") < fc.SUGGEST_CUTOFF


# ------------------------------------------------------------------ the app
@pytest.fixture
def app(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "predictions.csv"))
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    assert not at.exception, at.exception
    return at


@pytest.mark.needs_data
def test_predict_tab_suggests_and_only_a_click_picks(app):
    box = {s.label: s for s in app.selectbox}
    before = (box["Fighter A"].value, box["Fighter B"].value)
    next(t for t in app.text_input if t.label == "Fighter name").set_value("Holy Holm").run()
    assert not app.exception, app.exception
    assert any(c.value == "Did you mean:" for c in app.caption)
    box = {s.label: s for s in app.selectbox}
    assert (box["Fighter A"].value, box["Fighter B"].value) == before          # nothing picked silently
    use_b = [b for b in app.button if b.label == "Use as Fighter B"]
    assert 1 <= len(use_b) <= 3
    use_b[0].click().run()
    assert not app.exception, app.exception
    assert {s.label: s for s in app.selectbox}["Fighter B"].value.startswith("Holly Holm  ·  ")


@pytest.mark.needs_data
def test_predict_tab_says_when_nothing_is_close(app):
    next(t for t in app.text_input if t.label == "Fighter name").set_value("Zzyzx Qwerty").run()
    assert not app.exception, app.exception
    assert any(c.value.startswith("No close match found") for c in app.caption)
    assert not [b for b in app.button if b.label.startswith("Use as Fighter")]


@pytest.mark.needs_data
def test_fight_card_lists_suggestions_and_keeps_the_fight(app):
    box = next(t for t in app.text_area if t.label == "Matchups, one per line")
    box.set_value("Kayla Harisson vs Amanda Nunes\nZzyzx Qwerty vs Amanda Nunes").run()
    assert not app.exception, app.exception
    card = app.tabs[1]
    captions = [c.value for c in card.caption]
    assert any(c.startswith("Did you mean: Kayla Harrison") for c in captions)
    assert any(c.startswith("No close match found") for c in captions)
    statuses = next(d for d in card.dataframe if "Status" in d.value.columns).value
    assert sorted(statuses["Line"]) == [1, 2]                                  # neither fight dropped
    assert (statuses["Status"] == fc.NEEDS_ATTENTION).all()
