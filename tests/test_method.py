"""Tests for the fight-ending model (src/method.py). Data is only read, and every
change is made to in-memory copies, so no project file is written.

Run from the project folder:  python -m pytest tests/test_method.py
"""

import numpy as np
import pandas as pd
import pytest

from src import method
from src.features import build_features, current_stats, load_processed


@pytest.fixture(scope="module")
def processed():
    return load_processed()


@pytest.fixture(scope="module")
def df():
    return method.load_method_data()


@pytest.fixture(scope="module")
def bundle():
    return method.load_method_model()


def swap_corners(df: pd.DataFrame) -> pd.DataFrame:
    """Same fights with red and blue exchanged."""
    ren = {c: ("b_" + c[2:] if c.startswith("r_") else "r_" + c[2:])
           for c in df.columns if c.startswith(("r_", "b_"))}
    return df.rename(columns=ren)


# ------------------------------------------------------------------ corner-neutral
@pytest.mark.needs_data
def test_swapping_fighters_gives_identical_inputs_and_distribution(df, bundle):
    sample = df.sample(300, random_state=1)
    X, Xs = method.inputs(sample), method.inputs(swap_corners(sample))
    pd.testing.assert_frame_equal(X, Xs)
    P = bundle["model"].predict_proba(X)
    assert np.array_equal(P, bundle["model"].predict_proba(Xs))


@pytest.mark.needs_data
def test_swapping_fighters_in_the_app_gives_identical_distribution(processed, bundle):
    fights, fighters = processed
    stats = current_stats(fights, fighters, pd.Timestamp("2025-06-01")).set_index("fighter_id")
    stats["division"] = "Lightweight"
    for i, j in [(0, 1), (10, 500), (42, 7)]:
        a, b = stats.iloc[i], stats.iloc[j]
        for rounds5, title in [(False, False), (True, True)]:
            ab = method.predict_method(bundle, a, b, "Lightweight", rounds5, title)
            ba = method.predict_method(bundle, b, a, "Lightweight", rounds5, title)
            assert ab == ba
    a, b = stats.iloc[0].copy(), stats.iloc[1].copy()
    b["division"] = "Welterweight"
    assert method.matchup_weight_class(a, b) == method.matchup_weight_class(b, a) == "Other"


def test_inputs_never_use_signed_differences():
    assert all(c.startswith(("sum_", "gap_", "wc_")) or c in {"no_stats_count", "five_rounds", "title_fight"}
               for c in method.INPUT_COLS)


# ------------------------------------------------------------------ probabilities
@pytest.mark.needs_data
def test_probabilities_sum_to_one(df, bundle):
    sample = df.sample(500, random_state=2)
    train = df[df.date < "2020-01-01"]
    for P in (bundle["model"].predict_proba(method.inputs(sample)),
              method.fit_base_rates_overall(train)(sample),
              method.fit_base_rates_cell(train)(sample)):
        assert P.shape == (len(sample), 3)
        assert np.allclose(P.sum(axis=1), 1) and (P > 0).all()


@pytest.mark.needs_data
def test_classes_and_target(df):
    assert method.CLASSES == ["KO/TKO", "Submission", "Decision"]
    assert set(df["method"]) == set(method.METHOD_CLASS)          # no draws, NCs, DQs, overturned
    assert (df["result_status"] == "win").all()
    assert (df.loc[df.method == "TKO - Doctor's Stoppage", "method_class"] == "KO/TKO").all()
    assert set(df.loc[df.method.str.startswith("Decision"), "method_class"]) == {"Decision"}


# ------------------------------------------------------------------ walk-forward
@pytest.mark.needs_data
def test_no_fold_trains_at_or_after_test_start(df, monkeypatch):
    seen = []
    real_fit = method.fit_model

    def spy(train):
        seen.append(train)
        return real_fit(train)

    monkeypatch.setattr(method, "fit_model", spy)
    pred = method.walk_forward(df)
    years = sorted(pred.fold.unique())
    assert years == [2022, 2023, 2024, 2025, 2026] and len(seen) == 5
    for year, train in zip(years, seen):
        start = pd.Timestamp(year=year, month=1, day=1)
        assert train["date"].max() < start
        test = pred[pred.fold == year]
        assert (test["date"] >= start).all() and (test["date"] < start + pd.DateOffset(years=1)).all()
        assert set(test.fight_id).isdisjoint(train.fight_id)
        assert (test["train_last"] < start).all()


# ------------------------------------------------------------------ leakage
CUTOFF = pd.Timestamp("2010-01-01")


@pytest.fixture(scope="module")
def early(processed):
    """Fights up to 2012 (enough history, quick to rebuild)."""
    fights, fighters = processed
    return fights[fights.date < "2013-01-01"].copy(), fighters


def method_inputs(fights, fighters) -> pd.DataFrame:
    frame = method.method_frame(build_features(fights, fighters), fights)
    frame = frame[frame.date < CUTOFF].sort_values("fight_id").reset_index(drop=True)
    return pd.concat([frame[["fight_id"]], method.inputs(frame)], axis=1)


@pytest.mark.needs_data
def test_later_fights_do_not_change_earlier_inputs(early):
    fights, fighters = early
    want = method_inputs(fights, fighters)
    assert len(want) > 900

    # 1. Remove every fight on or after the cutoff.
    pd.testing.assert_frame_equal(method_inputs(fights[fights.date < CUTOFF], fighters), want)

    # 2. Alter them: flip results, change methods, formats and fight stats.
    rng = np.random.default_rng(0)
    alt = fights.copy()
    later = (alt.date >= CUTOFF) & (alt.result_status == "win")
    flip = later & (rng.random(len(alt)) < 0.5)
    alt.loc[flip, "winner_id"] = np.where(alt.loc[flip, "winner_id"] == alt.loc[flip, "r_id"],
                                          alt.loc[flip, "b_id"], alt.loc[flip, "r_id"])
    alt.loc[flip, "r_win"] = 1 - alt.loc[flip, "r_win"]
    alt.loc[later, "method"] = rng.choice(["KO/TKO", "Submission", "Decision - Unanimous"], later.sum())
    alt.loc[later, "time_format"] = "5 Rnd (5-5-5-5-5)"
    for c in ["r_sig_landed", "b_sig_landed", "r_td_success", "b_td_success", "r_kd", "b_kd", "seconds_fought"]:
        alt.loc[later, c] = alt.loc[later, c] * 3 + 1
    got = method_inputs(alt, fighters)
    pd.testing.assert_frame_equal(got, want)

    # Sanity: the alteration does change fights after the cutoff.
    after = lambda f: method.inputs(method.method_frame(build_features(f, fighters), f).query("date >= @CUTOFF"))
    assert not after(fights).reset_index(drop=True).equals(after(alt).reset_index(drop=True))
