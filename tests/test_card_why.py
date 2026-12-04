""""Why the model picks who it picks" on the Fight card.

Run from the project folder:  python -m pytest tests/test_card_why.py
"""

import math

import numpy as np
import pandas as pd
import pytest

from src import card_why as cw
from src import fight_card as fc
from src.features import load_processed
from src.predict import explain, intercept, load_model, matchup


def fighter(**kw):
    base = {"days_since_last": 200.0, "finish_rate": 0.5, "age": 30.0, "height": 70.0, "reach": 72.0,
            "slpm": 4.0, "sapm": 3.5, "str_acc": 0.45, "str_def": 0.55, "td_per15": 1.5, "td_acc": 0.4,
            "td_def": 0.6, "glicko": 1600.0, "stance": "Orthodox"}
    return pd.Series({**base, **kw})


@pytest.fixture(scope="module")
def bundle():
    return load_model()


@pytest.fixture(scope="module")
def pair():
    a = fighter(age=27.0, glicko=1750.0, reach=75.0, stance="Southpaw", td_def=0.45)
    b = fighter(age=31.0, glicko=1600.0, reach=72.0, slpm=5.2, finish_rate=np.nan)
    return a, b


def test_listed_and_rest_sum_to_the_log_odds_exactly(bundle, pair):
    a, b = pair
    p, pushes = explain(bundle, matchup(a, b, bundle["features"]))
    fav = cw.toward_favourite(pushes, p >= 0.5)
    pos, neg, rest = cw.split(fav)
    # Every input appears exactly once across the three parts, with its own push.
    assert sorted(pd.concat([pos, neg, rest])["column"]) == sorted(bundle["features"])
    assert len(pos) <= 3 and len(neg) <= 1 and (pos["push"] > 0).all() and (neg["push"] < 0).all()
    total = math.fsum([*pos["push"], *neg["push"], *rest["push"]]) + intercept(bundle)
    assert total == math.fsum(fav["push"]) + intercept(bundle)
    p_fav = max(p, 1 - p)
    assert total == pytest.approx(cw.log_odds(p_fav), abs=1e-12)
    # The top "for" inputs really are the largest positive pushes.
    assert pos["push"].min() >= fav.loc[fav["push"] > 0, "push"].nlargest(3).min()


def test_swapping_the_fighters_flips_every_sign(bundle, pair):
    a, b = pair
    _, ab = explain(bundle, matchup(a, b, bundle["features"]))
    _, ba = explain(bundle, matchup(b, a, bundle["features"]))
    ab, ba = ab.set_index("column"), ba.set_index("column").loc[ab.set_index("column").index]
    assert (ab["push"].to_numpy() == -ba["push"].to_numpy()).all()             # exact
    both = ab["difference"].notna()
    assert (ab.loc[both, "difference"].to_numpy() == -ba.loc[both, "difference"].to_numpy()).all()


@pytest.mark.needs_data
def test_card_rows_flip_exactly_and_give_the_same_reasons(bundle):
    fights, fighters = load_processed()
    as_of = fights["date"].max()
    people = fc.roster(fights, fighters, as_of).reset_index().set_index("fighter_id")
    ids = list(people.index[300:316])
    for a, b in zip(ids[::2], ids[1::2]):
        ab = fc.predict_fight(bundle, people, fights, a, b, as_of)
        ba = fc.predict_fight(bundle, people, fights, b, a, as_of)
        pa, pb = ab["_pushes_a"].set_index("column"), ba["_pushes_a"].set_index("column")
        assert (pa["push"] == -pb.loc[pa.index, "push"]).all()
        assert ab["_log_odds_a"] == -ba["_log_odds_a"]
        ra, rb = cw.fight_reasons(ab), cw.fight_reasons(ba)
        if ab["A win chance"] != ab["B win chance"]:
            assert (ra["pick"], ra["for"], ra["against"]) == (rb["pick"], rb["for"], rb["against"])
        # The row's log-odds is the model's: it gives back the row's win chance.
        assert 1 / (1 + math.exp(-ab["_log_odds_a"])) == pytest.approx(ab["A win chance"], abs=5e-5)


@pytest.mark.parametrize("column, d, text", [
    ("diff_age", -4.0, "age: younger by 4 years"),
    ("diff_age", 2.5, "age: older by 2.5 years"),
    ("diff_reach", 3.0, "reach: longer by 3 in"),
    ("diff_glicko", 151.6, "rating: 152 points higher"),
    ("diff_str_def", -0.07, "striking defence: 7 points lower"),
    ("diff_td_per15", 1.25, "takedowns: 1.25 more per 15 minutes"),
    ("diff_days_since_last", -120.0, "time since last fight: 120 days shorter"),
    ("diff_stance_edge", 1.0, "stance: southpaw against an orthodox opponent"),
    ("diff_finish_rate", np.nan, "finish rate: unknown for one fighter"),
])
def test_plain_labels(column, d, text):
    assert cw.plain_label(column, d) == text


def test_markdown_lists_fights_in_card_order(bundle, pair):
    a, b = pair
    p, pushes = explain(bundle, matchup(a, b, bundle["features"]))
    rows = [{"Fight #": n, "Fighter A": f"A{n}", "Fighter B": f"B{n}", "A win chance": p,
             "B win chance": 1 - p, "_pushes_a": pushes} for n in (2, 1)]
    text = cw.markdown(rows)
    assert text.index("**1. ") < text.index("**2. ")
    assert text.count("For: ") == 2 and text.count("Against: ") == 2


def run_card(text, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "p.csv"))
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    next(t for t in at.text_area if t.label == "Matchups, one per line").set_value(text).run()
    assert not at.exception, at.exception
    return [e for e in at.tabs[1].expander if e.label == "Why the model picks who it picks"]


@pytest.mark.needs_data
def test_app_shows_one_entry_per_predicted_fight(tmp_path, monkeypatch):
    fights, fighters = load_processed()
    _, _, sample = fc.sample_card(fights, fighters.set_index("fighter_id")["name"])
    why = run_card(sample, tmp_path, monkeypatch)
    assert len(why) == 1
    shown = why[0].markdown[0].value
    assert shown.count("For: ") == len(sample.splitlines())


@pytest.mark.needs_data
def test_app_shows_no_reasons_while_names_are_unresolved(tmp_path, monkeypatch):
    assert run_card("Zzqx Wvvy vs Qqqz Xxxy", tmp_path, monkeypatch) == []
