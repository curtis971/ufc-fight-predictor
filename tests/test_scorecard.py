"""Tests for src/scorecard.py and the walk-forward predictions file.

Synthetic data, except one check that python src/evaluate.py writes the CSV
(it reads the real data, read only, and writes to a temporary folder).
Run from the project folder:  python -m pytest tests/test_scorecard.py
"""

import numpy as np
import pandas as pd
import pytest

import src.evaluate as ev
from src import scorecard as sc


def synthetic(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    p_a = rng.uniform(0.05, 0.95, n)
    p_a[:3] = 0.5                                          # dead-even fights
    a_won = (rng.random(n) < p_a).astype(int)
    return p_a, a_won


def test_favourite_view_is_corner_neutral():
    p_a, a_won = synthetic()
    v = sc.favourite_view(p_a, a_won)
    swapped = sc.favourite_view(1 - p_a, 1 - a_won)
    pd.testing.assert_frame_equal(v, swapped)
    assert (v["p_fav"] >= 0.5).all() and (v.loc[:2, "fav_won"] == 0.5).all()


def test_tier_counts_add_up_to_the_total():
    p_a, a_won = synthetic()
    v = sc.favourite_view(p_a, a_won)
    t = sc.tier_table(v)
    assert t["tier"].tolist() == sc.TIERS
    assert t["fights"].sum() == len(v) == 1000
    # The tiers are the app's own (fight_card.confidence).
    assert t.set_index("tier").loc["coin flip", "fights"] == (v["p_fav"] < 0.55).sum()
    assert t.set_index("tier").loc["strong", "fights"] == (v["p_fav"] > 0.65).sum()


def test_calibration_bins_add_up():
    p_a, a_won = synthetic()
    v = sc.favourite_view(p_a, a_won)
    b = sc.calibration_bins(v)
    assert b["fights"].sum() == len(v)
    assert b["bin"].tolist() == ["50–60%", "60–70%", "70–80%", "80–90%", "90–100%"]
    assert ((b["predicted"] >= 0.5) & (b["predicted"] <= 1)).all()
    edge = sc.calibration_bins(sc.favourite_view([1.0, 0.0, 0.6], [1, 0, 1]))   # 100% and 60% edges
    assert edge["fights"].sum() == 3 and edge.set_index("bin").loc["90–100%", "fights"] == 2


def test_wilson_interval():
    lo, hi = sc.wilson(62, 100)
    # By hand: centre (0.62 + 1.96²/200) / (1 + 1.96²/100) = 0.6156, half-width 0.0935.
    assert lo == pytest.approx(0.5221, abs=1e-4) and hi == pytest.approx(0.7090, abs=1e-4)
    assert sc.wilson(0, 10)[0] == 0.0 and sc.wilson(10, 10)[1] == pytest.approx(1.0, abs=1e-12)
    assert all(np.isnan(sc.wilson(0, 0)))


def test_strong_vs_lean_sentence_is_read_from_the_data():
    def table(strong_k, lean_k, n=200):
        v = pd.DataFrame({"p_fav": [0.7] * n + [0.6] * n,
                          "fav_won": [1] * strong_k + [0] * (n - strong_k) + [1] * lean_k + [0] * (n - lean_k)})
        return sc.tier_table(v)
    assert sc.strong_vs_lean(table(160, 110)).startswith("Yes: strong picks won 80.0%")
    assert "don't overlap" in sc.strong_vs_lean(table(160, 110))
    assert "could partly be chance" in sc.strong_vs_lean(table(128, 120))
    assert sc.strong_vs_lean(table(110, 130)).startswith("No:")
    empty = sc.tier_table(pd.DataFrame({"p_fav": [0.6], "fav_won": [1]}))
    assert sc.strong_vs_lean(empty).startswith("There are not enough")


def test_predictions_csv_written_by_save_function(tmp_path):
    df = pd.DataFrame({"fight_id": ["f1", "f2"], "r_id": ["a", "c"], "b_id": ["b", "d"]})
    pred = pd.DataFrame({"fight_id": ["f2", "f1"], "date": pd.to_datetime(["2023-01-07", "2022-05-01"]),
                         "y": [0, 1], "p": [0.41234567, 0.7]})
    out = ev.save_walk_forward_predictions(pred, df, tmp_path / "wfp.csv")
    back = pd.read_csv(tmp_path / "wfp.csv")
    assert back.columns.tolist() == ["date", "fight_id", "fighter_a_id", "fighter_b_id", "p_a", "a_won"]
    assert back["fighter_a_id"].tolist() == ["c", "a"] and back["a_won"].tolist() == [0, 1]
    assert back["p_a"].tolist() == [0.412346, 0.7] and len(out) == 2


@pytest.mark.needs_data
def test_evaluate_main_writes_the_predictions_csv(tmp_path, monkeypatch):
    """python src/evaluate.py (no arguments) writes both files; real data read only."""
    monkeypatch.setattr(ev, "WALK_FORWARD", tmp_path / "walk_forward.json")
    monkeypatch.setattr(ev, "WALK_FORWARD_PREDICTIONS", tmp_path / "walk_forward_predictions.csv")
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    ev.main([])
    wf = pd.read_json(tmp_path / "walk_forward.json", typ="series")
    csv = pd.read_csv(tmp_path / "walk_forward_predictions.csv")
    assert len(csv) == wf["fights"]
    v = sc.favourite_view(csv["p_a"], csv["a_won"])
    assert sc.summary(v)["log_loss"] == pytest.approx(wf["log_loss"], abs=1e-5)
