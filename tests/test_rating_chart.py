"""Fighter rating history with the RD band (profiles.rating_history_rd) and the
Fighters tab chart. Reads the processed data only; temporary journal path.

Run from the project folder:  python -m pytest tests/test_rating_chart.py
"""

import numpy as np
import pandas as pd
import pytest

from src import profiles
from src.features import load_processed

AS_OF = pd.Timestamp("2026-11-29")


@pytest.fixture(scope="module")
def data():
    fights, fighters = load_processed()
    names = fighters.set_index("fighter_id")["name"]
    counts = pd.concat([fights["r_id"], fights["b_id"]]).value_counts()
    return fights, names, counts, profiles.ratings_before(fights, AS_OF)


@pytest.mark.needs_data
def test_recomputed_ratings_equal_the_stored_ones(data):
    """The RD comes from glicko_update on the stored pre-night values; the ratings it
    gives must be exactly the stored post-night ratings, so the band is the engine's."""
    fights, names, counts, ratings = data
    sample = list(counts.index[:25]) + list(counts[counts == 3].index[:15]) + list(counts[counts == 1].index[:5])
    for fid in sample:
        h = profiles.rating_history_rd(fights, names, fid, AS_OF, ratings)
        np.testing.assert_allclose(h["rating"], h["rating_check"], rtol=0, atol=1e-9)
        assert (h["rd"] > 0).all() and (h["rd"] <= 350).all()
        assert (h["low"] < h["rating"]).all() and (h["rating"] < h["high"]).all()
        np.testing.assert_allclose(h["high"] - h["rating"], profiles.RD_BAND * h["rd"])


@pytest.mark.needs_data
def test_history_only_uses_fights_before_the_date(data):
    fights, names, counts, _ = data
    fid = counts.index[0]
    when = pd.Timestamp("2015-01-01")
    h = profiles.rating_history_rd(fights, names, fid, when)
    assert (h["date"] < when).all()
    assert len(h) < counts[fid]


def _fighters_tab(tmp_path, monkeypatch, fighter_id, names):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("UFC_JOURNAL_PATH", str(tmp_path / "predictions.csv"))
    at = AppTest.from_file("../app.py", default_timeout=180).run()
    box = next(s for s in at.selectbox if s.label == "Fighter profile")
    option = next(o for o in box.options if o.startswith(names[fighter_id] + "  ·  "))
    box.set_value(option).run()
    assert not at.exception, at.exception
    return at.tabs[2]


@pytest.mark.needs_data
def test_app_long_career_fighter_gets_the_chart(tmp_path, monkeypatch, data):
    fights, names, counts, _ = data
    unique = names[~names.duplicated(keep=False)]
    fid = next(f for f in counts.index if f in unique.index)
    tab = _fighters_tab(tmp_path, monkeypatch, fid, names)
    assert not any("a rating history needs at least 3" in i.value for i in tab.info)
    assert any("Shaded: rating" in c.value for c in tab.caption)


@pytest.mark.needs_data
def test_app_fighter_with_under_3_fights_gets_a_message(tmp_path, monkeypatch, data):
    fights, names, counts, _ = data
    unique = names[~names.duplicated(keep=False)]
    recent = pd.concat([fights.loc[fights["date"] >= "2025-01-01", c] for c in ("r_id", "b_id")])
    fid = next(f for f in counts[counts == 2].index if f in unique.index and f in set(recent))
    tab = _fighters_tab(tmp_path, monkeypatch, fid, names)
    assert any(i.value.endswith("a rating history needs at least 3.") for i in tab.info)
    assert not any("Shaded: rating" in c.value for c in tab.caption)
