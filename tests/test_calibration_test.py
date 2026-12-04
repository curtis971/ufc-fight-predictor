"""Tests for the slope-only calibration candidate (src/calibration_test.py). Synthetic data.

Run from the project folder:  python -m pytest tests/test_calibration_test.py
"""

import numpy as np
import pandas as pd
import pytest

import src.evaluate as ev
from src import calibration_test as ct
from src.train import FEATURE_COLS


def synthetic(n=6000, seed=0, start="2012-01-01", days=4000):
    """Fights spread over ~11 years; the result follows a logistic model of two inputs,
    so the base model is (close to) perfectly calibrated."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLS))), columns=FEATURE_COLS)
    z = 0.9 * X["diff_glicko"] - 0.5 * X["diff_age"]
    df = X.assign(r_win=(rng.random(n) < 1 / (1 + np.exp(-z))).astype(float),
                  date=pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, days, n), unit="D"),
                  fight_id=[f"f{i}" for i in range(n)])
    return df.sort_values("date").reset_index(drop=True)


def test_swapping_corners_swaps_the_output_exactly():
    df = synthetic()
    train = df[df["date"] < "2022-01-01"]
    predict = ct.fit(train)
    X = df[df["date"] >= "2022-01-01"]
    p, swapped = predict(X), predict(-X[FEATURE_COLS])
    assert np.array_equal(swapped, 1 - p)                         # exact, not approximate
    assert np.array_equal(ct.symmetric_sigmoid(1.3, -np.array([0.0, 0.7, -2.0])),
                          1 - ct.symmetric_sigmoid(1.3, np.array([0.0, 0.7, -2.0])))


def test_a_well_calibrated_model_gets_a_slope_of_about_1():
    predict = ct.fit(synthetic(n=12000, seed=1)[lambda d: d["date"] < "2022-01-01"])
    assert predict.slope == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("true_slope", [0.6, 1.5])
def test_the_slope_fit_recovers_over_and_under_confidence(true_slope):
    rng = np.random.default_rng(2)
    z = rng.normal(0, 1.2, 20000)
    y = (rng.random(len(z)) < 1 / (1 + np.exp(-true_slope * z))).astype(int)
    assert ct.fit_slope(z, y) == pytest.approx(true_slope, rel=0.08)


def test_calibration_data_is_out_of_fold_and_before_the_test_year():
    df = synthetic()
    train = df[df["date"] < "2022-01-01"]
    z, y, years = ct.calibration_data(train)
    assert ct.test_year_of(train) == 2022
    assert years == [2017, 2018, 2019, 2020, 2021]
    in_years = train["date"].dt.year.isin(years).sum()
    assert len(z) == len(y) == in_years                       # every calibration-year fight, once


def test_walk_forward_candidate_only_sees_earlier_fights():
    df = synthetic(n=8000, start="2014-01-01", days=4200)
    seen = []
    pred = ev.walk_forward(lambda train: (seen.append(train), ct.fit(train))[1], df)
    for (year, start, _, _), train in zip(ev.folds(df), seen):
        assert train["date"].max() < start
        assert set(pred[pred.fold == year].fight_id).isdisjoint(train.fight_id)


def test_accuracy_unchanged_by_a_slope():
    df = synthetic()
    train, test = df[df["date"] < "2022-01-01"], df[df["date"] >= "2022-01-01"]
    p_cal, p_base = ct.fit(train)(test), ev.baseline(train)(test)
    assert np.array_equal(p_cal > 0.5, p_base > 0.5)


def test_plain_words():
    assert ct.plain_words(1.0).startswith("about right")
    assert ct.plain_words(0.95).startswith("slightly over-confident")
    assert ct.plain_words(1.05).startswith("slightly under-confident")
    assert "70% pick becomes 70.0%" in ct.plain_words(1.0)


def test_not_a_retest_candidate():
    from src import retest_after_refresh as rt
    assert ct.NAME not in rt.CANDIDATE_NAMES and "platt_slope" not in ev.CANDIDATES
