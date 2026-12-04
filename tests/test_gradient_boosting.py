"""Tests for the gradient-boosting candidate (src/gradient_boosting.py). Reads data only.

Run from the project folder:  python -m pytest tests/test_gradient_boosting.py
"""

import json

import numpy as np
import pytest

import src.evaluate as ev
from src import gradient_boosting as gb
from src.train import FEATURE_COLS


@pytest.fixture(scope="module")
def fitted():
    df = ev.load_data()
    train = df[df.date < "2015-01-01"]
    return gb.fit(train), df[df.date >= "2022-01-01"]


@pytest.mark.needs_data
def test_swapping_corners_swaps_probabilities_exactly(fitted):
    predict, test = fitted
    p = predict(test)
    swapped = test.copy()
    swapped[FEATURE_COLS] = -swapped[FEATURE_COLS]
    p_swapped = predict(swapped)
    assert np.allclose(p + p_swapped, 1, atol=1e-12)
    assert ((p > 0) & (p < 1)).all() and not np.allclose(p, 0.5)


@pytest.mark.needs_data
def test_trained_on_both_orderings_with_fixed_settings(fitted):
    predict, _ = fitted
    params = predict.model.get_params()
    assert {k: params[k] for k in gb.SETTINGS} == gb.SETTINGS
    assert ev.CANDIDATES["gradient_boosting"] is gb.fit and gb.fit.min_year_wins == 4


@pytest.mark.needs_data
def test_candidate_only_sees_training_rows(monkeypatch):
    df = ev.load_data()
    seen = []
    real = gb.fit
    pred = ev.walk_forward(lambda train: (seen.append(train), real(train))[1], df)
    for (year, start, _, _), train in zip(ev.folds(df), seen):
        assert train.date.max() < start
        assert set(pred[pred.fold == year].fight_id).isdisjoint(train.fight_id)
    saved = json.loads(ev.WALK_FORWARD.read_text(encoding="utf-8"))   # written by evaluate.py
    assert len(pred) == saved["fights"]
