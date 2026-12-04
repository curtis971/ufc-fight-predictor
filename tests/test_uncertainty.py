"""Tests for the uncertainty ranges (src/uncertainty.py) and how the app uses them.

Synthetic data where possible; the band-contains-the-point check uses a sample of
real matchups with the saved model and bootstrap file (read only).
Run from the project folder:  python -m pytest tests/test_uncertainty.py
"""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src import fight_card as fc
from src import uncertainty as u
from src.train import FEATURE_COLS, make_model, both_corners


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLS))), columns=FEATURE_COLS)
    X.iloc[rng.integers(0, n, 40), 3] = np.nan                       # some unknown stats
    z = 0.9 * X["diff_glicko"].fillna(0) - 0.5 * X["diff_age"].fillna(0)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    return X.assign(r_win=y, date=pd.Timestamp("2026-01-01"))


@pytest.fixture(scope="module")
def fitted():
    df = synthetic()
    W = u.fit_bootstrap(df, n_boot=60, seed=7)
    model = make_model().fit(*both_corners(df[FEATURE_COLS], df["r_win"].to_numpy(int)))
    bands = {"coefs": W, "features": FEATURE_COLS}
    return df, model, bands


def point_logit(model, X):
    filled = model.named_steps["fill_blanks"].transform(X)[0]
    return float((u.raw_weights(model) * filled).sum())


def test_raw_weights_reproduce_the_pipeline(fitted):
    df, model, _ = fitted
    X = df[FEATURE_COLS].iloc[:50]
    filled = model.named_steps["fill_blanks"].transform(X)
    np.testing.assert_allclose(1 / (1 + np.exp(-(filled @ u.raw_weights(model)))),
                               model.predict_proba(X)[:, 1], rtol=1e-10)


def test_corner_swap_swaps_the_bands_exactly(fitted):
    df, model, bands = fitted
    for i in range(40):
        X = df[FEATURE_COLS].iloc[[i]]
        lo, hi, med = u.band(bands, X, point_logit(model, X))
        lo2, hi2, med2 = u.band(bands, -X, point_logit(model, -X))
        assert (lo2, hi2, med2) == (1 - hi, 1 - lo, 1 - med)        # exact, not approximate
        assert lo <= hi


def test_band_always_contains_the_point_when_clamped(fitted):
    df, model, bands = fitted
    for i in range(40):
        X = df[FEATURE_COLS].iloc[[i]]
        z0 = point_logit(model, X)
        lo, hi, _ = u.band(bands, X, z0)
        assert lo <= 1 / (1 + np.exp(-z0)) <= hi


def test_stale_or_missing_file_hides_the_bands(tmp_path, fitted):
    _, _, bands = fitted
    path = tmp_path / "bootstrap_coefs.npz"
    bundle = {"trained_on": "2001-02-23 to 2026-11-21", "fights": 600, "features": FEATURE_COLS}
    assert u.load_bands(bundle, path) is None                              # missing
    u.save(path, bands["coefs"], FEATURE_COLS, "2026-11-21", 600)
    assert u.load_bands(bundle, path) is not None                          # matches
    for stale in ({"trained_on": "2001-02-23 to 2027-04-25"}, {"fights": 650},
                  {"features": FEATURE_COLS[:-1]}):
        assert u.load_bands({**bundle, **stale}, path) is None, stale


@pytest.mark.needs_data
def test_fight_card_range_column_swaps_exactly_and_is_blank_without_bands(fitted, monkeypatch):
    """predict_fight with fake people: listing the fighters the other way swaps the column."""
    from src.features import load_processed
    from src.predict import load_model
    bundle = load_model()
    bands = u.load_bands(bundle)
    if bands is None:
        pytest.skip("models/bootstrap_coefs.npz missing or stale: run python src/uncertainty.py")
    fights, fighters = load_processed()
    as_of = fights["date"].max()
    people = fc.roster(fights, fighters, as_of).reset_index().set_index("fighter_id")
    ids = list(people.index[200:212])
    for a, b in zip(ids[::2], ids[1::2]):
        ab = fc.predict_fight(bundle, people, fights, a, b, as_of, band_model=bands)
        ba = fc.predict_fight(bundle, people, fights, b, a, as_of, band_model=bands)
        ra, rb = ab["Range (A / B)"].split(" / "), ba["Range (A / B)"].split(" / ")
        assert ra == rb[::-1]
        assert fc.predict_fight(bundle, people, fights, a, b, as_of)["Range (A / B)"] == ""


def _real_band_sample(active_only: bool, n: int = 200):
    """(point, low, high, median) for random real matchups as of 29 Nov 2026 (read only)."""
    from src import profiles
    from src.features import load_processed
    from src.predict import explain, intercept, load_model, matchup
    bundle = load_model()
    bands = u.load_bands(bundle)
    if bands is None:
        pytest.skip("models/bootstrap_coefs.npz missing or stale: run python src/uncertainty.py")
    fights, fighters = load_processed()
    when = dt.date(2026, 11, 29)
    people = fc.roster(fights, fighters, when).reset_index().set_index("fighter_id")
    if active_only:
        people = people[people["last_fight"] >= pd.Timestamp(when) - pd.Timedelta(days=profiles.ACTIVE_DAYS)]
    rng = np.random.default_rng(5)
    ids = people.index.to_numpy()
    out = []
    for _ in range(n):
        a, b = rng.choice(ids, 2, replace=False)
        X = matchup(people.loc[a], people.loc[b], bundle["features"])
        p, pushes = explain(bundle, X)
        out.append((p, *u.band(bands, X, pushes["push"].sum() + intercept(bundle), clamp=False)))
    return out


@pytest.mark.needs_data
def test_band_contains_the_point_on_real_matchups():
    """Any two fighters in the data, including long-retired ones: the raw 10-90% range
    (not widened) contains the saved model's prediction."""
    for p, lo, hi, _ in _real_band_sample(active_only=False):
        assert lo <= p <= hi


@pytest.mark.needs_data
def test_bootstrap_median_is_close_to_the_point_for_active_fighters():
    """Active fighters (last UFC fight within the app's 540-day window): the bootstrap
    median is within 0.02 of the saved model's prediction. (Pairs with a fighter last
    seen in 1994-2002 can exceed it, by up to about 0.03: reported, not hidden.)"""
    for p, lo, hi, med in _real_band_sample(active_only=True):
        assert lo <= p <= hi
        assert abs(med - p) <= 0.02
