"""'What to expect from this card': the exact distribution of correct picks.

Run from the project folder:  python -m pytest tests/test_card_outlook.py
"""

import datetime as dt
import html
import itertools

import numpy as np
import pytest

from src import card_outlook as co


def brute_force(p):
    """P(k right) by listing every win/loss combination (2^N of them)."""
    out = np.zeros(len(p) + 1)
    for outcome in itertools.product((0, 1), repeat=len(p)):
        prob = np.prod([q if won else 1 - q for q, won in zip(p, outcome)])
        out[sum(outcome)] += prob
    return out


@pytest.mark.parametrize("n", range(0, 9))
def test_exact_distribution_matches_brute_force(n):
    rng = np.random.default_rng(n)
    p = rng.uniform(0.5, 0.95, n)
    dist = co.correct_picks_distribution(p)
    assert len(dist) == n + 1
    np.testing.assert_allclose(dist, brute_force(p), rtol=0, atol=1e-12)
    assert dist.sum() == pytest.approx(1.0, abs=1e-12)
    assert (dist >= 0).all()


def test_coin_flip_card_of_4_has_mean_2_and_is_binomial():
    o = co.outlook([0.5] * 4)
    assert o["mean"] == 2.0
    np.testing.assert_allclose(o["dist"], np.array([1, 4, 6, 4, 1]) / 16)
    assert (o["low"], o["high"]) == (1, 3)                    # P(<=0)=1/16 < 0.1 <= P(<=1); P(<=2)=11/16 < 0.9
    assert co.sentence([0.5] * 4) == "The model expects about 2.0 of the 4 picks to be right (80% range: 1 to 3)."


def test_one_fight_and_no_fights():
    o = co.outlook([0.7])
    np.testing.assert_allclose(o["dist"], [0.3, 0.7])
    assert (o["mean"], o["low"], o["high"]) == (pytest.approx(0.7), 0, 1)
    assert co.sentence([0.7]) == "The model expects about 0.7 of the 1 pick to be right (80% range: 0 to 1)."
    assert co.outlook([]) is None and co.sentence([]) is None


def test_percentiles_are_the_10th_and_90th():
    p = [0.9, 0.8, 0.75, 0.6, 0.55, 0.7]
    o = co.outlook(p)
    cdf = np.cumsum(o["dist"])
    assert cdf[o["low"]] >= 0.10 and (o["low"] == 0 or cdf[o["low"] - 1] < 0.10)
    assert cdf[o["high"]] >= 0.90 and (o["high"] == 0 or cdf[o["high"] - 1] < 0.90)
    assert o["mean"] == pytest.approx(sum(p))


def test_favourite_chances_are_corner_neutral():
    p_a = np.array([0.3, 0.5, 0.8])
    np.testing.assert_allclose(co.favourite_chances(p_a), [0.7, 0.5, 0.8])
    np.testing.assert_allclose(co.favourite_chances(1 - p_a), co.favourite_chances(p_a))


def test_event_report_has_the_sentence():
    from src import event_report as er
    from src import fight_card as fc
    rows = [{"Fight #": i, "Fighter A": f"A{i}", "Fighter B": f"B{i}", "A win chance": 0.5, "B win chance": 0.5,
             "Range (A / B)": "", "Pick": f"A{i}", "Confidence": "coin flip", "Goes the distance": 0.5, "Flags": ""}
            for i in range(1, 5)]
    page = er.build(fc.card_table(rows), "Test", dt.date(2026, 12, 5), "2026-11-21", er.load_track_record())
    assert "The model expects about 2.0 of the 4 picks to be right (80% range: 1 to 3)." in page
    assert html.escape(co.CAVEAT) in page


@pytest.mark.needs_data
def test_app_shows_the_sentence_under_the_card(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from src import fight_card as fc
    from src.features import load_processed
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "p.csv"))
    fights, fighters = load_processed()
    _, _, sample = fc.sample_card(fights, fighters.set_index("fighter_id")["name"])
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    shown = [m.value for m in at.tabs[1].markdown if m.value.startswith("The model expects about")]
    assert shown == []                                              # empty card: nothing shown
    next(t for t in at.text_area if t.label == "Matchups, one per line").set_value(sample).run()
    table = next(d.value for d in at.tabs[1].dataframe if "Pick" in d.value.columns)
    expected = co.sentence(co.favourite_chances(table["A win chance"]))
    assert [m.value for m in at.tabs[1].markdown if m.value.startswith("The model expects about")] == [expected]
    assert any(c.value == co.CAVEAT for c in at.tabs[1].caption)
