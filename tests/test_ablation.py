"""Tests for the feature-ablation candidates (src/ablation.py). Reads data only.

Run from the project folder:  python -m pytest tests/test_ablation.py
"""

import pytest
import numpy as np
import pandas as pd

import src.evaluate as ev
from src import ablation
from src.train import FEATURE_COLS


def test_groups_cover_every_feature_once():
    cols = [c for g in ablation.GROUPS.values() for c in g]
    assert sorted(cols) == sorted(FEATURE_COLS)
    assert ablation.GROUPS["glicko"] == ["diff_glicko"]
    assert len(ablation.candidates()) == len(FEATURE_COLS) + 1


@pytest.mark.needs_data
def test_ablation_candidate_is_corner_neutral_and_drops_only_its_feature():
    df = ev.load_data()
    train, test = df[df.date < "2022-01-01"], df[df.date >= "2022-01-01"]
    cand = ablation.without("age")
    assert cand.columns == [c for c in FEATURE_COLS if c != "diff_age"]
    predict = cand(train)
    p = predict(test)
    swapped = test.copy()
    swapped[FEATURE_COLS] = -swapped[FEATURE_COLS]
    assert np.allclose(predict(swapped), 1 - p)          # swapping corners swaps the chances
    zeros = pd.DataFrame(0.0, index=[0], columns=FEATURE_COLS)
    assert np.allclose(predict(zeros), 0.5)              # no intercept
    changed = test.assign(diff_age=test["diff_age"] + 10)
    assert np.array_equal(predict(changed), p)           # the removed feature is ignored
