"""Tests for the evaluation harness (src/evaluate.py).

Run from the project folder:  python -m pytest
"""

import json

import numpy as np
import pandas as pd
import pytest

import src.evaluate as ev
from src.train import FEATURE_COLS


@pytest.fixture(scope="module")
def df():
    return ev.load_data()


@pytest.mark.needs_data
def test_folds_are_last_five_qualifying_years(df):
    years = ev.fold_years(df)
    counts = df.groupby(df["date"].dt.year).size()
    assert len(years) == 5
    assert all(counts[y] >= ev.MIN_FIGHTS_PER_YEAR for y in years)
    assert years == sorted(counts[counts >= ev.MIN_FIGHTS_PER_YEAR].index[-5:])


@pytest.mark.needs_data
def test_no_fold_trains_at_or_after_test_start(df, monkeypatch):
    """Every training set (and the temperature split inside it) ends before 1 Jan of the test year."""
    seen, splits = [], []

    def spy(train):
        seen.append(train)
        return ev.baseline(train)

    real_split = ev.calibration_split

    def spy_split(train, *a, **k):
        inner, calib = real_split(train, *a, **k)
        splits.append((train, inner, calib))
        return inner, calib

    monkeypatch.setattr(ev, "calibration_split", spy_split)
    pred = ev.walk_forward(spy, df)
    ev.walk_forward(ev.temperature, df)

    starts = [start for _, start, _, _ in ev.folds(df)]
    assert len(seen) == len(splits) == len(starts) == 5
    for start, train, (t_train, inner, calib), year in zip(starts, seen, splits, ev.fold_years(df)):
        assert train["date"].max() < start
        assert t_train["date"].max() < start
        assert inner["date"].max() < calib["date"].min() and calib["date"].max() < start
        assert len(inner) + len(calib) == len(t_train)
        # last 12 months of the training data, nothing older
        assert calib["date"].min() >= t_train["date"].max() - pd.DateOffset(months=12)
        test = pred[pred.fold == year]
        assert (test["date"] >= start).all() and (test["date"] < start + pd.DateOffset(years=1)).all()
        assert set(test.fight_id).isdisjoint(train.fight_id)


@pytest.mark.needs_data
def test_temperature_no_intercept_and_corner_neutral(df):
    train = df[df["date"] < pd.Timestamp("2025-01-01")]
    test = df[df["date"] >= pd.Timestamp("2025-01-01")]
    predict = ev.temperature(train)
    assert np.isfinite(predict.temperature) and predict.temperature > 0

    X = test[FEATURE_COLS]
    p, p_swapped = predict(X), predict(-X)
    assert np.allclose(p_swapped, 1 - p)              # p(A beats B) = 1 - p(B beats A)
    zeros = pd.DataFrame(0.0, index=[0], columns=FEATURE_COLS)
    assert np.allclose(predict(zeros), 0.5)           # no intercept: no edge -> 50%

    # The fitted multiplier itself has no intercept: p = sigmoid(T * z), so z=0 -> 0.5.
    rng = np.random.default_rng(0)
    z = rng.normal(size=500)
    y = (rng.random(500) < 1 / (1 + np.exp(-2 * z))).astype(int)
    T = ev.fit_temperature(z, y)
    assert 1.5 < T < 2.7                              # recovers the true multiplier (2)
    assert ev.fit_temperature(-z, 1 - y) == pytest.approx(T)


def test_bootstrap_reproducible():
    diff = np.random.default_rng(3).normal(size=1000)
    a, b = ev.paired_bootstrap(diff, seed=7), ev.paired_bootstrap(diff, seed=7)
    assert a == b
    assert ev.paired_bootstrap(diff, seed=8) != a
    assert a["ci_low"] < a["mean"] < a["ci_high"]


@pytest.mark.needs_data
def test_compare_reproducible(df, tmp_path):
    r1 = ev.compare(ev.temperature, "temperature", df, out_dir=tmp_path)
    r2 = ev.compare(ev.temperature, "temperature", df, out_dir=None)
    assert r1["log_loss_diff"] == r2["log_loss_diff"]
    assert r1["verdict"] == r2["verdict"]
    pd.testing.assert_frame_equal(r1["candidate_scores"], r2["candidate_scores"])
    assert (tmp_path / "calibration_temperature_vs_baseline.csv").exists()
    assert len(pd.read_csv(tmp_path / "calibration_temperature_vs_baseline.csv")) == 10


@pytest.mark.needs_data
def test_verdict_rule(df, monkeypatch):
    """PROMOTE only when the whole interval is below zero."""
    for lo, hi, want in [(-0.01, -0.001, "PROMOTE"), (-0.01, 0.001, "DON'T PROMOTE"),
                         (0.001, 0.01, "DON'T PROMOTE")]:
        monkeypatch.setattr(ev, "paired_bootstrap",
                            lambda d, n, s, lo=lo, hi=hi: {"mean": 0, "ci_low": lo, "ci_high": hi})
        assert ev.compare(ev.baseline, "x", df, out_dir=None)["verdict"] == want


@pytest.mark.needs_data
def test_old_split_reproduced(df):
    """The baseline reproduces the current model's single split from metrics.json."""
    got = ev.old_split_check(df)
    want = ev.old_split_expected()
    saved = json.loads((ev.MODELS / "metrics.json").read_text(encoding="utf-8"))
    assert got["test_fights"] == want["test_fights"] == saved["test_fights"]
    for k in ("accuracy", "log_loss", "brier"):
        assert got[k] == pytest.approx(want[k], abs=1e-9), k


def test_baseline_is_the_glicko_model():
    from src.elo_variants import RATING_COL
    from src.train import RATING_FEATURE
    assert RATING_COL == RATING_FEATURE == "diff_glicko"
    assert "diff_glicko" in FEATURE_COLS and "diff_elo" not in FEATURE_COLS
