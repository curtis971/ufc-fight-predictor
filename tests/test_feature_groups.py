"""Leakage and corner-neutrality tests for the opt-in feature groups
(layoff, age_curve, form) in src/features.py, and their harness candidates.

Run from the project folder:  python -m pytest
"""

import json

import numpy as np
import pandas as pd
import pytest

import src.evaluate as ev
from src.features import (
    AGE_CENTRE, FEATURE_GROUPS, FORM_PRIOR, FORM_WINDOW, LONG_LAYOFF_DAYS,
    build_features, group_columns, group_features, load_processed,
)

ALL = list(FEATURE_GROUPS)
GROUP_DIFFS = group_columns(ALL)
GROUP_SIDES = [f"{s}_{c}" for s in ("r", "b") for g in ALL for c in FEATURE_GROUPS[g]]


@pytest.fixture(scope="module")
def data():
    fights, fighters = load_processed()
    return fights, fighters, group_features(fights, fighters, ALL).merge(
        fights[["fight_id", "date", "r_id", "b_id"]], on="fight_id")


def same_night_fight_ids(fights: pd.DataFrame) -> np.ndarray:
    long = pd.concat([fights[["fight_id", "date", "r_id"]].set_axis(["fight_id", "date", "fid"], axis=1),
                      fights[["fight_id", "date", "b_id"]].set_axis(["fight_id", "date", "fid"], axis=1)])
    return long[long.duplicated(["fid", "date"], keep=False)].fight_id.unique()


def brute_force(fights, fighters, fighter_id, date) -> dict:
    """The slow, obvious way, using only this fighter's fights on earlier dates."""
    prior = fights[((fights.r_id == fighter_id) | (fights.b_id == fighter_id)) & (fights.date < date)]
    nan = float("nan")
    days = (date - prior.date.max()).days if len(prior) else nan

    res = prior[prior.result_status != "no_contest"]
    score = np.where(res.winner_id == fighter_id, 1.0,
                     np.where(res.winner_id.isna(), 0.5, 0.0))
    order = np.lexsort((-score, res.date.to_numpy()))  # by date, wins before losses on a night
    last = score[order][-FORM_WINDOW:]
    form = (last.sum() + FORM_PRIOR * 0.5) / (len(last) + FORM_PRIOR) if len(last) else nan

    dob = fighters.set_index("fighter_id").dob.get(fighter_id)
    age = (date - dob).days / 365.25 if pd.notna(dob) else nan
    return {
        "layoff_missing": int(not len(prior)),
        "log_layoff": np.log1p(days),
        "long_layoff": float(days > LONG_LAYOFF_DAYS) if len(prior) else nan,
        "form3": form,
        "age_missing": int(np.isnan(age)),
        "age_sq_c": (age - AGE_CENTRE) ** 2,
    }


@pytest.mark.needs_data
def test_matches_brute_force(data):
    fights, fighters, g = data
    same_night = same_night_fight_ids(fights)
    assert len(same_night) > 0
    # Random fights, same-night tournament bouts, and recent fights (long histories).
    sample = pd.concat([g.sample(60, random_state=11), g[g.fight_id.isin(same_night[:15])], g.tail(5)])
    for _, row in sample.iterrows():
        for side in ("r", "b"):
            want = brute_force(fights, fighters, row[f"{side}_id"], row["date"])
            for name, w in want.items():
                got = row[f"{side}_{name}"]
                assert np.isclose(got, w, equal_nan=True), f"{row.fight_id} {side}_{name}: {got} vs {w}"


@pytest.mark.needs_data
def test_same_night_bouts_do_not_see_each_other(data):
    """A fighter's second bout of a tournament night has the same pre-fight values as the first.
    (Not 'matchup': it multiplies by the opponent's rates, so it differs by opponent by design;
    its per-fighter inputs are the damage / grappling_style rates checked here.)"""
    fights, _, g = data
    own = [g_ for g_ in ALL if g_ != "matchup"]
    long = pd.concat([g[["date", "r_id", *[f"r_{c}" for g_ in own for c in FEATURE_GROUPS[g_]]]]
                      .set_axis(["date", "fid", *[c for g_ in own for c in FEATURE_GROUPS[g_]]], axis=1),
                      g[["date", "b_id", *[f"b_{c}" for g_ in own for c in FEATURE_GROUPS[g_]]]]
                      .set_axis(["date", "fid", *[c for g_ in own for c in FEATURE_GROUPS[g_]]], axis=1)])
    multi = long[long.duplicated(["fid", "date"], keep=False)]
    assert len(multi) > 0
    spread = multi.groupby(["fid", "date"]).nunique(dropna=False).max()
    assert (spread <= 1).all(), spread[spread > 1]


def _check_past_unchanged(original: pd.DataFrame, rebuilt: pd.DataFrame, past_ids) -> None:
    a = original.set_index("fight_id").loc[past_ids, GROUP_SIDES + GROUP_DIFFS]
    b = rebuilt.set_index("fight_id").loc[past_ids, GROUP_SIDES + GROUP_DIFFS]
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.needs_data
def test_removing_later_fights_does_not_change_the_past(data):
    fights, fighters, g = data
    dates = np.sort(fights.date.unique())
    for cutoff in (pd.Timestamp(dates[len(dates) // 3]), pd.Timestamp(dates[-40])):
        kept = fights[fights.date <= cutoff]
        rebuilt = group_features(kept, fighters, ALL)
        _check_past_unchanged(g, rebuilt, kept.fight_id)


@pytest.mark.needs_data
def test_altering_later_fights_does_not_change_the_past(data):
    fights, fighters, g = data
    dates = np.sort(fights.date.unique())
    cutoff = pd.Timestamp(dates[len(dates) // 2])
    future = (fights.date >= cutoff).to_numpy()  # includes the cutoff night itself
    rng = np.random.default_rng(1)

    s = fights.copy()
    # Flip every future winner, then turn some future fights into draws / no contests.
    w = future & fights.winner_id.notna().to_numpy()
    s.loc[w, "winner_id"] = np.where(fights.loc[w, "winner_id"] == fights.loc[w, "r_id"],
                                     fights.loc[w, "b_id"], fights.loc[w, "r_id"])
    pick = future & (rng.random(len(s)) < 0.2)
    s.loc[pick, "winner_id"] = np.nan
    s.loc[pick, "result_status"] = rng.choice(["draw", "no_contest"], size=pick.sum())
    # Move future fights later by 0-400 days (they stay on or after the cutoff).
    s.loc[future, "date"] = s.loc[future, "date"] + pd.to_timedelta(rng.integers(0, 400, future.sum()), "D")

    rebuilt = group_features(s, fighters, ALL)
    past = g.fight_id[(g.date < cutoff).to_numpy()]
    _check_past_unchanged(g, rebuilt, past)
    # Cutoff night itself: altering that night's results must not change its own features.
    night = fights.fight_id[fights.date == cutoff]
    s2 = fights.copy()
    s2.loc[fights.date == cutoff, "winner_id"] = np.where(
        fights.loc[fights.date == cutoff, "winner_id"] == fights.loc[fights.date == cutoff, "r_id"],
        fights.loc[fights.date == cutoff, "b_id"], fights.loc[fights.date == cutoff, "r_id"])
    _check_past_unchanged(g, group_features(s2, fighters, ALL), night)
    # Not trivially passing: later fights SHOULD change.
    later = g.fight_id[(g.date > cutoff).to_numpy()]
    assert not g.set_index("fight_id").loc[later, GROUP_DIFFS].equals(
        rebuilt.set_index("fight_id").loc[later, GROUP_DIFFS])


@pytest.mark.needs_data
def test_corner_neutral(data):
    """Swapping red and blue in the raw data negates every diff and swaps the sides."""
    fights, fighters, g = data
    swapped = fights.rename(columns=lambda c: "b_" + c[2:] if c.startswith("r_")
                            else "r_" + c[2:] if c.startswith("b_") else c)
    swapped["r_win"] = 1 - fights["r_win"]
    rebuilt = group_features(swapped, fighters, ALL).set_index("fight_id").loc[g.fight_id]
    orig = g.set_index("fight_id")
    for col in GROUP_DIFFS:
        assert np.allclose(rebuilt[col], -orig[col]), col
        assert orig[col].notna().all(), f"{col} has blanks; the model would see NaN"
    for c in (c for g_ in ALL for c in FEATURE_GROUPS[g_]):
        pd.testing.assert_series_equal(rebuilt[f"r_{c}"], orig[f"b_{c}"], check_names=False)


@pytest.mark.needs_data
def test_debut_and_missing_age_give_zero_difference(data):
    _, _, g = data
    either_debut = (g.r_layoff_missing == 1) | (g.b_layoff_missing == 1)
    assert either_debut.any()
    assert (g.loc[either_debut, ["diff_log_layoff", "diff_long_layoff", "diff_form3"]] == 0).all().all()
    assert (g.diff_layoff_missing == g.r_layoff_missing - g.b_layoff_missing).all()
    assert g.loc[g.r_layoff_missing == 1, ["r_log_layoff", "r_form3"]].isna().all().all()

    either_age = (g.r_age_missing == 1) | (g.b_age_missing == 1)
    assert either_age.any()
    assert (g.loc[either_age, "diff_age_sq_c"] == 0).all()
    assert (g.diff_age_missing == g.r_age_missing - g.b_age_missing).all()


@pytest.mark.needs_data
def test_default_build_has_no_group_columns(data):
    fights, fighters, _ = data
    feats = build_features(fights, fighters)
    assert not set(GROUP_DIFFS + GROUP_SIDES) & set(feats.columns)
    with pytest.raises(ValueError):
        group_columns(["nope"])


# ------------------------------------------------------------------ harness side
@pytest.fixture(scope="module")
def df_groups():
    return ev.load_data(ALL)


@pytest.mark.needs_data
def test_baseline_unchanged_with_group_columns(df_groups):
    got = ev.old_split_check(df_groups)
    want = ev.old_split_expected()
    saved = json.loads((ev.MODELS / "metrics.json").read_text(encoding="utf-8"))
    assert got["test_fights"] == want["test_fights"] == saved["test_fights"]
    for k in ("accuracy", "log_loss", "brier"):
        assert got[k] == pytest.approx(want[k], abs=1e-9), k


@pytest.mark.parametrize("name", ["layoff", "age_curve", "form", "layoff+age_curve+form"])
@pytest.mark.needs_data
def test_group_candidate_corner_neutral_and_train_only(df_groups, name):
    cand = ev.resolve(name)
    start = pd.Timestamp("2025-01-01")
    train, test = df_groups[df_groups.date < start], df_groups[df_groups.date >= start]
    predict = cand(train)
    X = test[cand.columns]
    assert np.allclose(predict(-X), 1 - predict(X))
    zeros = pd.DataFrame(0.0, index=[0], columns=cand.columns)
    assert np.allclose(predict(zeros), 0.5)


def test_log_experiment_upserts(tmp_path):
    scores = pd.DataFrame({"log_loss": [0.64]}, index=["pooled"])
    r = {"candidate": "x", "candidate_scores": scores, "baseline_scores": scores, "verdict": "DON'T PROMOTE",
         "log_loss_diff": {"mean": 0.0, "ci_low": -0.001, "ci_high": 0.001}}
    path = tmp_path / "experiments.csv"
    ev.log_experiment(r, path, date="2026-01-01")
    ev.log_experiment(r, path, date="2026-01-01")
    ev.log_experiment({**r, "candidate": "y"}, path, date="2026-01-01")
    t = pd.read_csv(path)
    assert list(t.candidate) == ["x", "y"]
    assert list(t.columns) == ["candidate", "pooled_log_loss", "baseline_log_loss", "diff",
                               "ci_low", "ci_high", "verdict", "date"]
